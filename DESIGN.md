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
| **2** | `perno/core/*` | Zero-vtable P2300 `Sender`/`Receiver`/`OperationState`, 32B `IntrusiveOpHeader`, linear `not Deinitable` `InFlightOp`/`BufLease`, bounded trampoline, combinators |
| **3** | `perno/mem/*` | `CalibratedClock` (`UInt128` mul-shift), `HugeArena`, `CancelQuarantine`, `SlabAllocator`, 4-level `TimingWheel` |
| **4** | `perno/proactor/*` | `Proactor` trait, `SimProactor` (DST), shared `ReadinessAdapter`, `KqueueProactor`, `IoUringProactor`, opt-in `EpollProactor`, `WindowsIocpProactor` |
| **5** | `perno/sched/*`, `perno/sync/channels.mojo` | `CoreShard` 9-step reactor loop, `HeartbeatMonitor` fork-join compute, `Runtime`, typed `CoreSpscChannel` / `Oneshot` / `CoreMpscChannel` |
| **6** | `perno/fiber/*` | Stackful fibers (`pop.inline_asm` + `.s` DWARF CFI oracle), `StackPool` with `mprotect(PROT_NONE)` guard pages & `sigaltstack` |
| **7** | `perno/io/*` | Monomorphized `Io`, `EagerIo`, `ProactorIo`, `IoGroup`, `IoSelect`, `TcpListener`, `TcpStream`, `RecvStream`, `UdpSocket`, `File` |
| **8** | `perno_gpu/` | Independent package bridging Perno reactors to MAX GPU pinned `HostBuffer` + non-blocking `CompletionFlag` polling |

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
  - Exposes `try_pop_into(mut out)` (zero `Optional` tag overhead) and 2-segment wraparound `try_push_batch` / `try_pop_batch` (amortizing `STLR` across batches — reaching `313.4 M msgs/s` at `B=16` on Apple M1).
  - Slot pointers cast through `.unsafe_bitcast[Self.T]()` so arbitrary non-trivially-movable `T: Movable` types work with zero heap allocations. `try_push_or_return` supports linear non-`Deinitable` `T`, while `try_push` constrains `conforms_to(Self.T, Deinitable)`.
- **`VyukovMpscNode` & `VyukovMpscQueue`**:
  - `VyukovMpscNode` is an 8-byte `Atomic[UInt]` (`next`), ABI-locked to offset 0 of `IntrusiveOpHeader` for zero-wrapper intrusive enqueueing.
  - `_tail` (`Atomic[UInt]`) and `_head` (`UInt`) reside on separate `@align(128)` cache lines.
  - Uses `0` as a relocation-safe sentinel for `&self.stub` so `__init__` holds no self-referential pointer.
  - `push()` performs a single wait-free `Atomic[UInt]._xchg[ordering=Ordering.acquire_release]` followed by a `release` store to `prev[].next`.
  - `try_pop()` is strictly non-blocking: returns a 16B Mojo 1.3 `__union PopResult` (`BL-40`, reflection `Equatable` `BL-42`) with cases `.empty`, `.retry_later` (never spinning on the 1-instruction producer publication window), or `.item(ptr)`, eliminating pointer-to-int laundering.
  - `has_pending_nonblocking()` inspects `head != tail` and `head.next != 0` so `CoreShard` Step I.3 treats `RETRY_LATER` as non-empty and never parks over an in-flight push.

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
  - `IoError` uses reflection `Equatable` and `match` in `write_to` / `from_win32_error` (`BL-42`).
- **In-Place `init_with` Staging, `__union SelectValue`, Stop Cancellation & Linear Multi-Branch Combinators (`perno/core/combinators.mojo`, `perno/core/stop.mojo`)**:
  - `PinnedSlot[T]` wraps `!pop.array<1, T>` with conditional `Deinitable where IsTriviallyDeinitable[T]` plus explicit `unsafe_deinit()` / `unsafe_forget()` (`BL-27`), preventing silent leaks of non-trivial `T` at compile time while keeping zero-cost `-O2` codegen for `ThenOp`, `LetValueOp`, `WhenAllOp`, `IoSelectOp`, and `WithTimeoutOp`.
  - `SelectValue[A, B]` is a Mojo 1.3 `__union` (`BL-40`), cutting payload size by up to `47%` (`24 B → 16 B` for `Int`, `136 B → 72 B` for 64 B payloads) with branchless register-only `is_first` while still supporting `A == B`.
  - Single-path combinators (`Just`, `Then`, `LetValue`) AND timeout/select paths (`WithTimeout`, `IoSelect`, `RecvTimeoutSender`, `RecvBufferedTimeoutSender`) support linear `not Deinitable` `BufLease` values cleanly, entering non-blocking `Draining` until all branches/timers finish.
  - `StopSource` / `StopToken` / `StopCallbackNode` + `StopTokenProvider` / `StopAwareSender` wire zero-allocation intrusive cancellation directly into `WithTimeout`, `IoSelect`, `SleepSender`/`SleepOp`, and all TCP ops (`submit_cancel` fires on timeout expiration instead of hanging).
- **Bounded Trampoline, Standalone Drain & Doorbells (`trampoline.mojo`, `waker.mojo`)**:
  - `run_or_defer` bounds inline completion recursion to `INLINE_DEPTH_LIMIT = 16`, spilling deeper chains to `worker.push_lifo(op)`. On `WorkerHandle.standalone()` (`BL-22`), `@inline(.never) _defer_standalone_drain` drains overflow chains through a stack-allocated `IntrusiveOpQueue` with `0` heap allocs and `0` fast-path overhead (`1000/1000` completions instead of dropping past depth 16).
  - `DoorbellHandle` (`Send, Sync`) and `ShardWaker` (`Send, Sync`) pair `VyukovMpscQueue.push` with a Dekker `fence(sequential)` + `compare_exchange` wakeup gate.

### 3.2 Linear Tokens, Origin-Tracked Spans & Dynamic `SEND_ZC` `CQE_F_NOTIF` (`perno/core/linear.mojo`)

- **`InFlightOp[buf_origin, P: AsyncCancelSink]` (`not Movable, not Deinitable`) & `ScopedInFlightOp` (`InFlightScope`)**:
  - Compiler enforces consumption via `await_complete(deinit self, mut proactor, mut worker)` or `cancel_and_drain(deinit self, mut proactor, mut worker)` (including across `raise` boundaries).
  - Owning linear `ScopedInFlightOp` (constructed in place via `out scoped` by `@staticmethod InFlightOp.scope(buf_ptr, buf_len, fd, ref proactor, ref worker, op_kind=OpKind.RECV)` since `InFlightOp` is `not Movable`) tracks borrowed proactor/worker/buffer origins with `__accesses(none ...)` contracts and provides a single `def __exit__(deinit self)` that works across `raises IoError`, `raises Error`, and normal exits.
  - Tracks `_pinned_hdr` set at `header_ptr()` so `deinit self` consumption always operates on the exact submitted header address.
  - **Dynamic `WAIT_NOTIF` State Machine**: no static `_needs_notif` field; `_inflight_complete_cb` transitions `SUBMITTED -> WAIT_NOTIF` dynamically if a non-`NOTIF` CQE on `OpKind.SEND_ZC` carries `IORING_CQE_F_MORE`, preserving the first CQE's byte count until the delayed `IORING_CQE_F_NOTIF` CQE moves `state -> DONE`.
  - `cancel_and_drain` enforces a `state == DONE` early-exit guard so completed operations never issue a spurious `ASYNC_CANCEL`.
- **`OwnedInFlightOp`, `BufLease` & Owning `BufLeaseScope`**:
  - `OwnedInFlightOp` references a slab-allocated `IntrusiveOpHeader`; `cancel_to_quarantine()` transfers only the 8 B slab pointer + `CleanupFn` into `CancelQuarantine` without moving `IntrusiveOpHeader`.
  - `BufLease` (`Movable, not Deinitable`) returns origin-tracked `Span[UInt8, origin_of(self)]` from `as_span(ref self)` (making use-after-release a compile-time error at 0B / 0ns cost), marks move/scope methods `@inline(.always)` (`BL-30`), and releases via `release[P: BufferRecycler](deinit self, mut proactor)`. All 5 `not Deinitable else "..."` messages on `InFlightOp`, `ScopedInFlightOp`, `OwnedInFlightOp`, `BufLease`, and `BufLeaseScope` include concrete fix idioms (`BL-39`).
  - Owning linear `BufLeaseScope` (40 B, `not Deinitable`) tracks the recycler origin with `__accesses(none ...)` and provides a single `def __exit__(deinit self)` releasing the lease cleanly across `raises IoError`, `raises Error`, and normal returns.

### 3.3 64 KiB-Aligned Slab, Arena & 4-Level Timing Wheel (`perno/mem/`)

- **`HugeArena` & `CancelQuarantine` (`perno/mem/arena.mojo`)**:
  - Maps 2 MiB-aligned virtual chunks (over-alloc + head/tail `munmap` trim on 16 KiB-page macOS; `MADV_HUGEPAGE` on Linux) using `std.math.align_up` (`BL-43`) and carves strictly 64 KiB-aligned segments; `alloc_aligned_chunk` validates `size > 0` and power-of-two `align > 0` returning `None` on invalid inputs (`BL-21`).
  - `CancelQuarantine` tracks slab-allocated `IntrusiveOpHeader` pointers until `state == DONE` **and** `(flags & IORING_CQE_F_MORE) == 0` (preventing premature reaping of `SEND_ZC` / multishot headers while kernel notifications are still pending) and reaps them via `CleanupFn` with zero dependency on `core/linear.mojo`.
- **`SlabAllocator` (`perno/mem/slab.mojo`, `BL-24`, `BL-33`, `BL-37`)**:
  - 7 power-of-two size classes (`64..4096` B) in 64 KiB-aligned segments with a 128 B `@align(128)` `SegmentHeader` at offset 0 (`ptr & ~UInt(65535)`).
  - Local alloc/free is purely single-threaded O(1) pointer linking (`3.03 ns/op` raw); remote frees (`owner_shard_id != current_shard_id`) overlay `VyukovMpscNode` at offset 0 of the freed `>= 64 B` block and push onto the owner's `VyukovMpscQueue` via `free_remote_raw(ptr)` (`BL-24`, used by `CoreMpscChannel` for zero-leak slab envelope reclaim) for batch reclamation via `reclaim_remote_frees()`.
  - Accounting counters (`seg[].free_count`, `_local_allocs`, `_local_frees`) are gated behind `comptime ENABLE_SLAB_STATS = get_defined_bool["PERNO_SLAB_STATS", False]()` (`BL-33`/`BL-37`) so the default fast path pays zero RMWs while `-D PERNO_SLAB_STATS=1` maintains exact `0..capacity` accounting (plus `SegmentHeader.count_free()` O(n) exact diagnostic).
- **`TimingWheel` (`perno/mem/wheel.mojo`, `BL-19`, `BL-37`)**:
  - 4 levels × 64 slots (`TICK_SHIFT = 18` = `262,144 ns`/tick, covering `64^4` ticks ≈ 73 minutes in O(1)) plus an overflow list, with `@inline(.always)` hot-path helpers (`4.88 ns/op` insert+cancel).
  - Uses `UInt128` saturating deadline math clamped to `MAX_WHEEL_TICK`, snapshot-drains `slot0` via `FIRING_LEVEL`/`DEFERRED_LEVEL` (preventing `delay=0` infinite reinsert loops while preserving O(1) sibling cancellation), jumps empty revolutions in O(1) via higher-level bitmaps (cutting a 1-day jump from `13 ms → 0 ms`), and keeps `current_tick = target_tick` (fixing `delay=0` 262 µs slip).

### 3.4 `Proactor` Trait, `DefaultProactor` & `SimProactor` DST (`perno/proactor/`)

- **`trait Proactor(AsyncCancelSink, BufferRecycler)` (`perno/proactor/traits.mojo`, `BL-41`, `BL-42`, `BL-43`)**:
  - Renamed from `trait.mojo` → `traits.mojo` (eliminating all backtick `` `trait` `` imports repo-wide) and re-exported in `perno/proactor/__init__.mojo` alongside cross-platform `comptime DefaultProactor` (`KqueueProactor` on macOS, `WindowsIocpProactor` on Windows, `IoUringProactor` on Linux; `BL-29`).
  - `RingProfile` conforms to `EnumLike` + reflection `Equatable` with exhaustive `match`; read-only buffers use `ImmPointer[UInt8, ImmUntrackedOrigin]` (`BL-41`).
  - All `submit_*` methods accept `mut worker: WorkerHandle` for zero-syscall inline completion via `run_or_defer`.
- **`SimProactor` (`perno/proactor/sim.mojo`)**:
  - Deterministic Simulation Testing (DST) engine seeded by `Xoshiro256**` with virtual monotonic clock, virtual socket pairs, listeners, and in-memory disk files.
  - Supports configurable fault injection (`short_io_pct`, `reorder_pct`, `enobufs_pct`, `delayed_notif_pct`, `cancel_race_pct`, `buf_inc_pct`) and tracks `allocated_slabs`, `freed_slabs`, `active_leases[bid]`, and `kernel_done[bid]` for leak-free verification.

---

## 4. Phase 2: `ReadinessAdapter`, `KqueueProactor` & Pure Layer-0 Pipelined Benchmark (Wave 3 / M2)

### 4.1 Shared `ReadinessAdapter`, `FdTable` & Opportunistic Inline Fast-Path (`perno/proactor/readiness.mojo`)

- **O(1) Direct-Indexed `FdTable`, Negative-FD Guard & Exact 128B Cache-Line `FdSlot` (`BL-04`, `BL-20`, `BL-28`)**:
  - `FdTable` pre-allocates compact **128 B** `FdSlot` entries (1 Apple Silicon cache line, `fd << 7` indexing, with compact **32 B** `PendingIo`; `0` hash lookups and `0` steady-state allocations, cutting idle connection footprint from `192 B → 168 B/conn`). Every `ReadinessAdapter.submit_*` entry point guards `if fd < 0:` and completes cleanly with `IoError.BADF.code` before indexing `_slots`.
  - Each `FdSlot` stores `read_ready`, `write_ready`, `read_armed`, `write_armed`, `connect_pending`, `read_avail_hint` (populated from XNU `kevent64` `ev.data` to skip speculative `EAGAIN` `recv()` on exact-size pipelined reads, bypassed on `EV_EOF`/errors/listeners), and inline `PendingIo` waiter slots (with `extra_*_waiters` fallback only for multiple concurrent operations on the same fd+direction).
  - When a non-blocking `connect` fails (`SO_ERROR != 0`, e.g., `ECONNREFUSED`), `on_fd_event` drains all queued `write_waiters` and `read_waiters` with the error code so queued operations never hang (`BL-20`). `submit_cancel` guards `INIT`/`DONE` states (`BL-25`), and `file_mpsc` atomic polling is skipped completely when `BlockingFilePool` has not been started (`BL-28`).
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

Measured on Apple Silicon M1 (`arm64-apple-darwin27.2.0`) with `mojo build -O3` and `DYLD_INSERT_LIBRARIES=/tmp/libperno_alloc_spy.dylib` using pure Layer-0 P2300 Senders/Receivers (`LetValue`, `Then`, `RecvBufferedSender`, `SendBytesSender`, `IntrusiveOpHeader`, origin-tracked `BufLease.as_span()`, `WorkerHandle` — **zero fibers**). All TCP workloads run with **separate server and client threads + separate `KqueueProactor` instances** (post-BL-18 honest harness, post-BL-28 `KqueueProactor` SOTA optimizations), reporting full-batch latency distinctly from amortized per-request time:

| Workload | `p50` / `batch_p50` | `p99` / `batch_p99` | Amortized `per_req` | Throughput (QPS) | `write_arms` | `alloc_spy` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TCP 2T `127.0.0.1` HTTP/1.1 (`P=16`, 1c)** | **`18.75 µs`** *(batch)* | `62.13 µs` *(batch)* | `1.171 µs/req` | **674,537 req/s** *(up to `918.7K`)* | **`0`** | **`0`** |
| **TCP 2T `127.0.0.1` RESP (`P=16`, 1c)** | **`18.25 µs`** *(batch)* | `53.79 µs` *(batch)* | `1.140 µs/req` | **744,618 req/s** | **`0`** | **`0`** |
| **TCP 2T `127.0.0.1` HTTP/1.1 RTT (`P=1`)** | `19.08 µs` *(XNU `netisr` floor)* | `57.04 µs` | `19.08 µs/req` | 43,448 req/s | **`0`** | **`0`** |
| **TCP 2T `127.0.0.1` RESP RTT (`P=1`)** | `19.17 µs` *(XNU `netisr` floor)* | `59.17 µs` | `19.17 µs/req` | 43,355 req/s | **`0`** | **`0`** |
| **`AF_UNIX` 1T Loopback HTTP/1.1 (`P=1`)** | **`2.291 µs`** | `5.708 µs` | `2.291 µs/req` | **344,528 req/s** | **`0`** | **`0`** |
| **`AF_UNIX` 1T Loopback RESP (`P=1`)** | **`2.208 µs`** | `5.541 µs` | `2.208 µs/req` | **363,079 req/s** | **`0`** | **`0`** |

*Note on XNU `127.0.0.1` TCP loopback*: On Darwin, `127.0.0.1` TCP routes through the asynchronous `netisr` loopback thread (`~19 µs` 2-thread 1-in-flight RTT), whereas 2-thread pipelining (`P=16`) sustains `675K–919K req/s` (`16.5–18.8 µs` batch p50) and `AF_UNIX` 1T `kqueue` round-trips run in `2.21–2.29 µs` median — all with **`0` heap allocations** across both server and client threads and **`0` `kevent64` write-arm syscalls**.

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
- **`IORING_CQE_F_NOTIF`, `IOU_PBUF_RING_INC` & `CANCEL_TAG_BIT` Completion Safety (`BL-01`, `BL-02`)**:
  - `IoUringProactor.process_cqe` tracks `SEND_ZC` dual completions via `OpStateCode.WAIT_NOTIF`: saves the primary byte count `res` on `CQE_F_MORE`, keeps payload buffers pinned without firing the completion callback or decrementing `_inflight_ops`, and dispatches the single completion + single `_inflight_ops` decrement only when `IORING_CQE_F_NOTIF` arrives.
  - `UringBufRingState` maintains per-`bid` `consumed_offset: List[Int]` (advancing by `res` across `IORING_CQE_F_BUF_MORE` incremental slices and resetting on kernel ring return) and widens `active_leases` to `List[UInt32]` (eliminating 65,536-lease `UInt16` wraparound UAF).
  - `submit_cancel` guards against clobbering `OpStateCode.DONE`/`IDLE`, tags synthetic `ASYNC_CANCEL` SQEs with `user_data = UInt64(Int(target_op)) | CANCEL_TAG_BIT` (`bit 0 = 1`), and `harvest_completions` discards cancel-SQE CQEs cleanly without touching `target_op` state.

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
- **`CoreMpscChannel[T]` (`BL-24`)**: Intrusive `VyukovMpscQueue` channel allocating `_MpscEnvelope[T]` from core-local `SlabAllocator` (`from_slab=True`) with heap fallback, reclaiming slab envelopes via `SlabAllocator.free_remote_raw` on both `try_recv()` and `__deinit__()` (spinning cleanly with `cpu_relax()` on `.retry_later()`).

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
- **Zero-Alloc High-Level Entry Points (`BL-31`)**: `Runtime[P]` exposes stack-pinned, zero-hot-path-allocation `compute[R, F]`, `parallel_for`, `parallel_for_chunks`, `parallel_reduce`, `block_on[S]` (2-phase atomic `fetch_add` handshake when started, direct `shard.block_on` when unstarted), and `run_fiber[R, F]` (supporting `raises IoError`, `raises Error`, and non-raising closures returning any `R: Movable & Deinitable`), waking sibling P-core shards for multi-core work stealing with zero manual `IntrusiveOpHeader`/`alloc` boilerplate.
- **`ScheduleOn` & Non-Reentrant `block_on`**: `ScheduleOn` transfers execution across shards via SPSC mesh (when `worker.shard_id == src`) or `ShardWaker` + `DoorbellHandle`. Both `CoreShard.block_on` and standalone `ops.block_on` reject reentrant nesting when `in_block_on` is already `True`.
- **Asymmetric P-Core / E-Core Topology (`LD-4`)**:
  - `RuntimeConfig` defaults to `detect_p_core_count()` P-core reactor shards pinned to `QOS_CLASS_USER_INITIATED` (or `QOS_CLASS_USER_INTERACTIVE` with `minimal_spin=True`) on macOS and `sched_setaffinity` on Linux, wired with an `N × N` `RigtorpSpsc` mesh, peer `compute_slot_ptr()` links, and `HeartbeatMonitor`.
  - Opt-in `enable_ecore_offload` spawns dedicated `QOS_CLASS_UTILITY` E-core offload workers (`_ECoreWorkerState` with `VyukovMpscQueue` inboxes) via `submit_ecore_offload`.
  - Graceful `shutdown()` quiesces registered `StopSource`s, sets `stop_flag`, rings all shard doorbells, waits for all shards to drain local/incoming/peer stealable tasks, joins P-core and E-core threads, stops `HeartbeatMonitor`, and sweeps `quarantine`/`slab` remote frees.

---

## 7. Phase 5: Stackful Fibers & Monomorphized Layer 5 `Io`

### 7.1 Stackful Fiber Context Switching (`perno/fiber/context.mojo`, `perno/fiber/asm/*.s`, `BL-16`)

- **Dual-Path Context Switch (`LD-2`, `BL-16`)**:
  - **Default Path (`PERNO_FIBER_USE_ASM_ORACLE == False`)**: Pure-Mojo `@inline(.never)` `_switch_context_impl` using `__mlir_op.pop.inline_asm`. On ARM64 at `-O1`+ without ASan (`_USE_NAKED_ARM64_SWITCH`), uses `_inline_asm_naked` (`isStackAligned=False`, no `~{x30}` clobber, saving/restoring `x29`/`x30` directly and ending with RAS-friendly direct `ret`, with redundant empty barriers removed) — emitting zero prologue/epilogue byte-identical to `switch_aarch64_darwin.s` (**`7.93 ns/switch`**, down from `14.94 ns/switch`, parity with C++20 `8.07 ns` & Zig `7.97 ns`). Falls back cleanly to frame-safe `_inline_asm_aligned` (`isStackAligned=True`, `adr`/`br`) at `-O0` or under ASan, and on x86_64 SysV.
  - **Oracle / Fallback Path (`-D PERNO_FIBER_USE_ASM_ORACLE=1`)**: `external_call["perno_fiber_switch", ...]` and `perno_fiber_trampoline` (Mach-O `_perno_fiber_switch` / `_perno_fiber_trampoline` on Darwin) backed by `switch_x86_64_sysv.s`, `switch_aarch64_linux.s`, and `switch_aarch64_darwin.s` with full `.cfi_startproc` / `.cfi_def_cfa` / `.cfi_offset` / `.cfi_endproc` unwind directives.
- **ABI Layouts**:
  - `FiberContextX86_64` (`64 B`, align `8`): saves/restores `rbx, rbp, r12, r13, r14, r15, rsp, rip`.
  - `FiberContextArm64` (`176 B`, align `8`): saves/restores all 21 callee-saved registers (`x19..x28`, `fp`, `lr`, `sp`, `d8..d15`) plus an `8 B` alignment pad at `0x68` so `d8..d15` sit on 16-byte boundaries; **never touches `x18`** on Darwin.

### 7.2 Virtual Stacks, Lazy `madvise` Watermark & `sigaltstack` Diagnostics (`perno/fiber/stack_pool.mojo`, `BL-12`)

- **`VirtualStack` & `StackPool`**: Allocates `FIBER_STACK_USABLE_BYTES = 65536` (`64 KiB`) + `FIBER_GUARD_PAGE_COUNT = 1` bottom page of `os_page_size()` (`16 KiB` on Apple Silicon, `4 KiB` on Linux), protecting the guard page via `mprotect(..., PROT_NONE)` and returning a 16B-aligned `stack_top`. Pool recycling uses **lazy `madvise` reclamation** (`DEFAULT_WARM_STACK_WATERMARK = 16`): `release(stack)` skips `madvise(MADV_FREE)` / `MADV_DONTNEED` while cached stacks stay within the warm watermark (with explicit `release(stack, reclaim)` and `reclaim_excess()` preserved; `munmap` on dealloc).
- **Signal-Safe Stack Overflow Diagnostics**:
  - `setup_thread_sigaltstack()` configures a per-thread alternate stack (`SIGSTKSZ_BYTES`: `131072` on macOS, `32768` on Linux) and `install_fiber_signal_handler()` installs an `SA_ONSTACK | SA_SIGINFO` handler for `SIGSEGV` and `SIGBUS`.
  - `_GuardRegistry` (retrieved via `KGEN_CompilerRT_GetOrCreateGlobal` / `GetGlobalOrNull`) tracks active `[guard_lo, guard_hi)` and `stack_top` bounds using lock-free atomics so the signal handler formats fault address vs fiber guard bounds using only async-signal-safe `write(2, ...)` before `_exit(139)`.

### 7.3 `Fiber`, Origin-Tracked `FiberExecutor[P, origin]` & `FiberIo[P]` (`perno/fiber/executor.mojo`, `BL-01`, `BL-07`, `BL-12`, `BL-23`, `BL-32`)

- **Zero-Alloc Stack-Top Embedded `Fiber` CB (`BL-12`, `BL-32`)**: `Fiber` (`not Movable`, offset-0 `resume_header: IntrusiveOpHeader`, `ctx`, `caller_ctx`, `stack`, `io_storage`, `io_wait: WaitNode`, `io_timer: TimerNode`) is placed directly at `(stack_top - size_of[Fiber]()) & ~align_mask` inside the pooled 64 KiB `VirtualStack` — eliminating per-spawn `malloc`/`dealloc` (**`41.1–41.8 ns/fiber` with `0` heap allocs**, a **`>40×`** speedup over `1,700–2,037 ns` + `20,000` allocs!). `FiberExecutor.run_fiber[R, F]` and free-function `run_fiber(mut shard, f)` unify `raises IoError`, `raises Error`, and non-raising closures returning any `R: Movable & Deinitable` (including `NoneType` and move-only structs) on stack-pinned `_RunBoxRet*` (`0` heap allocs).
- **Single-`poll_and_wait` Idle Loops & Hardened Live Cleanup (`BL-12`, `BL-23`)**: `run_until_idle()`, `run_until_done()`, and ready-first `run_one_tick()` (including `_exec_shard_drain_ready`) drain ready fibers before entering a single blocking `proactor.poll_and_wait(...)`, cutting `kevent64` syscalls by **`~50%–52%`** (`802 → 402`). `FiberExecutor.__deinit__` walks `_live_head` to cancel active timers, cancel in-flight proactor ops (`SUBMITTED`/`WAIT_NOTIF`), purge abandoned headers from `CoreShard` queues (`_exec_shard_purge_header`), and reclaim stacks with `0` leaks.
- **Origin-Tracked Borrowing (`BL-07`) & `SEND_ZC` `WAIT_NOTIF` (`BL-01`)**: `FiberExecutor[P: Proactor, origin: MutOrigin]` binds `ref[Self.origin] proactor` / `ref[Self.origin] shard` (0B/0ns, with `__accesses(none Self.origin)` on metadata queries), making silent ASAP destruction of the borrowed `CoreShard`/`Proactor` impossible at compile time. `_fiber_io_op_cb` tracks `SEND_ZC` `CQE_F_MORE` / `WAIT_NOTIF` / `F_NOTIF` so fibers never wake or free stacks before kernel DMA release.

### 7.4 Monomorphized Layer 5 `Io` & Async Networking / Files (`perno/io/*`, `BL-01`, `BL-07`, `BL-11`, `BL-30`, `BL-32`, `BL-38`, `BL-39`, `BL-41`)

- **`trait Io(BufferRecycler)` (`LD-5`, `perno/io/traits.mojo`, `BL-30`, `BL-41`, `BL-43`)**: Renamed from `trait.mojo` → `traits.mojo` and refines `BufferRecycler` directly (so `lease^.release(io)` and `with lease^.scope(io) as data:` compile on any `I: Io` with zero-cost `-O2` ASM parity). Zero-vtable capability passed explicitly as `mut io: I` in registers, providing `worker[origin: MutOrigin](ref[origin] self) -> ref[origin] WorkerHandle`, `async_op`, overloaded `async_run` and `concurrent`, `io_spawn_raw`, `io_await_wait_node`, `io_yield`, `io_accept`, `io_connect`, `io_recv`, `io_recv_buffered`, `io_send`, `io_recycle_buf`/`recycle_buf`, `io_file_read`, `io_file_write`, `io_fsync`, `io_close`, and `io_sleep_ns` (with unbound `ImmPointer[UInt8, _]` read-only params, `BL-41`).
  - **`EagerIo`**: Synchronous POSIX `Io` (`Fd = Int32`); `supports_concurrency()` returns `False` and `concurrent` / `io_spawn_raw` / `io_sleep_ns` raise `IoError.CONCURRENCY_UNAVAILABLE`.
  - **`ProactorIo[P: Proactor, origin: MutOrigin]`**: Origin-tracked synchronous/concurrent adapter borrowing `ref[Self.origin] proactor` / `ref[Self.origin] shard` (`__accesses(none Self.origin)` on metadata queries) with `_proactor_io_complete_cb` handling `SEND_ZC` `CQE_F_MORE`/`WAIT_NOTIF`/`F_NOTIF` cleanly before destroying stack `WaitNode`s.
  - **`FiberIo[P: Proactor]`**: Stackful fiber `Io` capability suspending onto `WaitNode` / `TimerNode` and spawning child fibers on `FiberExecutor[P, origin]`.
  - **`IoGroup[I]` & `IoSelect` (`io_select`)**: Structured child-task join group supporting `raises IoError`, standard `raises Error` + `wait_all_raising(io)` (`BL-32`), and infallible tasks (documenting `{var x}` by-value capture of copyable locals/pointers to prevent `-O3` ASAP stack-slot reuse before `wait_all`), plus two-branch deterministic/raced sender combinator (`__union SelectValue`).
- **TCP, UDP & Async File APIs (`perno/io/{tcp,udp,fs}.mojo`, `BL-30`, `BL-32`, `BL-38`, `BL-39`)**:
  - **TCP (`tcp.mojo`)**: Platform-normalized `SockAddr`, stop-aware Layer 0 P2300 Senders (`AcceptSender`, `ConnectSender`, `RecvSender`, `RecvBufferedSender`, `SendSender`, `SendLeaseSender`, `CloseSender`, `RecvTimeoutSender`, `RecvBufferedTimeoutSender`) wired to `submit_cancel` on `StopToken` cancellation (`BL-11`), `io`-parameterized `TcpListener.bind(io, addr)` returning `TcpListener[I.Fd]` (`BL-39`, eliminating cryptic `I.Fd == Int32` errors in generic `def f[I: Io]`), linear origin-tracked `ClosingListener` / `ClosingStream` `with` guards (`.closing(io)`, `BL-32`), `Deinitable` `ScopedIoLease` + `RecvStream.next_scoped(io)` / `next_or_eof(io)` (`BL-30`), and `@inline(.always)` `Span[UInt8, _]` overloads for `recv`/`recv_exact`/`send`/`send_all` (`BL-38`, byte-identical `-O2` ASM).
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
  - `GpuCompletionBridge[Q: EventQueryProvider = _DefaultEventQuery](Deinitable, not Movable)` pairs two non-blocking completion pathways with zero dedicated polling threads and an atomic `_xchg` single-completion claim guard (`_try_claim_gpu_completion`, `BL-26`) plus safe `cancel_event(op)`:
    1. External driver callbacks push intrusive `IntrusiveOpHeader` / `VyukovMpscNode` work via `bridge.waker` (`ShardWaker`) or immutable-`self` `notify_external(self, ...)` / `notify_external_node(self, ...)` updating an `OwnedPointer[Atomic[Int]]`-pinned `_total_external_wakes` (`BL-09`, `Ordering.release`/`Ordering.acquire`), so concurrent callback threads never lose increments, never double-complete against `TickPollHook`, and never hit ASAP heap-leak UAF.
    2. `as_tick_poll_hook()` (`tick_poll_hook()`) registers a `TickPollHook` invoking pointer-dispatched `poll_pending_ptr` during `CoreShard` Step C and Step I.3 (preventing `-O3` `mut self` value-in/copy-back clobbering) to poll active `EventQueryProvider` slots (`register_event`, `register_poll`, `register_poll_raw`, `register_poll_wait`) and dispatch ready operations via `run_or_defer(worker, op, 0, 0)`.
- **MAX Bridge Alignment (`perno_gpu/perno_gpu/max_bridge.mojo`, `BL-06`, `BL-35`)**:
  - `MaxHostBuffer[dtype]` (4096 B DMA-aligned via `HOST_DMA_ALIGN = Alignment.of_bytes[4096]()` on `_PinnedSlabBox` while keeping the 3-instr `_bzero` tailcall loop, `BL-35`; `as_span(ref self) -> Span[Scalar[Self.dtype], origin_of(self)]` via `unsafe_ptr=`, `BL-06`), `MaxCompletionFlag` (`Ordering.acquire` `load()`, `Ordering.release` `signal()`, `reset()`), `MaxPinnedIoBuffer`, and `MaxGpuEventPoller` mirror `max.gpu.host.{HostBuffer, CompletionFlag}` (`CompletionFlag.load() >= target_value`, **never** calling blocking `DeviceEvent.synchronize()`), allowing clean builds/tests on Mojo-only hosts while wrapping live MAX GPU handles via pointer/thunk hooks.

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

### 8.3 Honest Microbenchmark Suite (`pixi run bench-micro`)

Measured on Apple Silicon M1 (`arm64-apple-darwin27.2.0`), `mojo build -O3`, P-core `QOS_CLASS_USER_INITIATED` (`QOS_CLASS_USER_INTERACTIVE` for 2T SPSC RTT), **100% raw timings with ZERO loop-overhead subtraction**, `inlined_assembly` `"r,~{memory}"` / `"=r,0"` DCE barriers, and `DYLD_INSERT_LIBRARIES=/tmp/libperno_alloc_spy.dylib` (`-O3 --emit=asm` verified to emit `ldapr`/`ldapur`/`stlr`/`stlur` inside `_spsc_escaped_1t_kernel`):

| Benchmark | Measured (`pop.inline_asm`) | Measured (`-D PERNO_FIBER_USE_ASM_ORACLE=1`) | `alloc_spy` | Notes |
| :--- | :---: | :---: | :---: | :--- |
| 1a. `CalibratedClock.now_ns` (inlined OOO) | `0.590 ns/op` | `0.589 ns/op` | `0` | Raw OOO pipelined (`comptime shift=32`) |
| 1b. `CalibratedClock.now_ns` (non-inlined) | `1.339 ns/op` | `1.339 ns/op` | `0` | Cross-function call, single `extr #32` |
| 1c. `CalibratedClock.now_ns` (serialized `isb`) | `13.749 ns/op` | `13.749 ns/op` | `0` | True non-speculative `CNTVCT_EL0` latency |
| 2a. L0 `OpState` static fused (`Just\|Then`) | `0.429 ns/op` | `0.429 ns/op` | `0` | Proves zero-cost compile-time fusion |
| 2b. L0 `OpState` dynamic (`LetVal+Pin+2xHdrCB`) | `4.174 ns/op` | `4.172 ns/op` | `0` | Realistic `PinnedSlot` + 2× indirect CBs |
| 3. `SlabAllocator` local alloc + free (raw) | **`3.029 ns/op`** | **`3.029 ns/op`** | `0` | Single-block LIFO (`ENABLE_SLAB_STATS=False`) |
| 4. `TimingWheel` O(1) insert + cancel (raw) | `5.384 ns/op` | **`4.879 ns/op`** | `0` | 4-level bitmap wheel (`BL-19`/`BL-37`) |
| 5. `CoreShard` local spawn + LIFO (raw) | **`2.237 ns/op`** | `2.565 ns/op` | `0` | `runnext` + `dispatch_deferred` |
| 6a. `RigtorpSpsc` 1T escaped (real atomics) | `8.965 ns/op` (`111.5 M/s`) | `9.081 ns/op` (`110.1 M/s`) | `0` | Verified `ldapr`/`stlr` in `-O3` ASM |
| 6b. `RigtorpSpsc` 2T stream (single, CAP=256) | `47.65 ns/op` (`21.0 M/s`) | `52.14 ns/op` (`19.2 M/s`) | `0` | Cross-core unbatched |
| 6c. `RigtorpSpsc` 2T stream (`B=16`, CAP=1024) | `5.577 ns/op` (`179.3 M/s`) | **`5.009 ns/op` (`199.6 M/s`)** *(peak `313.4 M/s`)* | `0` | `try_push_batch`/`try_pop_batch` |
| 6d. `RigtorpSpsc` 2T cross-core RTT | `274.5 ns` (`137.3 ns` 1-way) | **`228.7 ns`** (`114.3 ns` 1-way) | `0` | `try_pop_into`, M1 P-core cluster variance |
| 7a. `Heartbeat` `join_pure` unpromoted (raw) | **`0.962 ns/op`** | **`0.962 ns/op`** | `0` | Opaque leaves, 0B frameless fast path |
| 7b. `Heartbeat` `join_recurse` Tree-Sum (16.7M) | **`2.538 ms` (`3.68×` vs `9.34 ms` seq)** | **`2.419 ms` (`3.29×` vs `7.97 ms` seq)** | `0` | 4 P-cores, 128B oldest-first deque |
| 8a. Stackful `FiberContext` switch | **`7.925 ns/switch`** | `9.051 ns/switch` | `0` | Pure-Mojo naked direct-`ret` beats `.s` |
| 8b. `FiberExecutor` spawn + run + recycle (20K) | **`41.82 ns/fiber`** | **`41.08 ns/fiber`** | **`0`** | `BL-12` stack-top CB + lazy `madvise` (`>40×`) |
| 9. Idle connection footprint | **`168 B/conn`** (`8+128+32`) | **`168 B/conn`** | — | Budget `< 512 B` (`TcpStream+128B FdSlot+Header`, `BL-28`) |
| 10. Hot-path `perno_alloc_spy_count()` | **`0`** | **`0`** | **`0`** | Strictly `== 0` across every timed region |

### 8.4 Honest Macrobenchmark Suite (`pixi run bench-macro`)

Fixed-allocation `HdrHistogram` (`p50`/`p99`/`p99.9`/`p99.99`), `getrusage` (`peak_rss_kb = 20736`, `voluntary = 57062`, `involuntary = 20059`), `alloc_spy` (`alloc_spy_active = True`, **`0` allocations across every timed workload**), syscall counters, and structured `CSV_BEGIN..CSV_END` / `JSON_BEGIN..JSON_END` output on Apple Silicon M1 (`-O3`, post-`BL-28`):

| Workload | Variant | QPS | `p50 (µs)` | `p99 (µs)` | `p99.9 (µs)` | `Syscalls` | `Allocs` | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| TCP Echo 64B (64c) | `Layer-0 Kqueue` | `143,492` | `311.3` | `1,703.9` | `1,769.5` | `403` | **`0`** | `write_arms=0`, `128B FdSlot` |
| TCP Echo 64B (64c) | `Layer-1 FiberIo` | **`169,265`** | `327.7` | `1,703.9` | `1,769.5` | `406` | **`0`** | Beats POSIX QPS & `2.2×` lower p99 |
| TCP Echo 64B (64c) | `POSIX Blocking (conc)` | `152,873` | `213.0` | `3,670.0` | `8,912.9` | — | `0` | 128 threads (`5.0×` worse p99.9) |
| TCP Echo 1024B (64c) | `Layer-0 Kqueue` | **`204,568`** | `311.3` | **`311.3`** | **`327.7`** | `401` | **`0`** | `BL-28`: `write_arms=0`, **`14.3×` lower p99 vs POSIX** |
| TCP Echo 1024B (64c) | `Layer-1 FiberIo` | **`182,703`** | `344.1` | **`376.8`** | `1,769.5` | `406` | **`0`** | `BL-12`+`BL-28`: **`11.8×` lower p99 vs POSIX** |
| TCP Echo 1024B (64c) | `POSIX Blocking (conc)` | `124,525` | `163.8` | `4,456.4` | `11,010.0` | — | `0` | 128 threads |
| TCP Echo 65536B (32c) | `Layer-0 Kqueue` | `55,850` | `524.3` | **`917.5`** | **`950.3`** | `164` | **`0`** | `write_arms=0` |
| TCP Echo 65536B (32c) | `Layer-1 FiberIo` | `50,455` | `589.8` | `2,097.2` | `2,621.4` | `168` | **`0`** | `BL-28`: **`+91%` QPS** vs `26.4K` pre-`BL-28` |
| TCP Echo 65536B (32c) | `POSIX Blocking (conc)` | `79,233` | `237.6` | `1,441.8` | `1,638.4` | — | `0` | 64 threads (`1.7×` worse p99.9 vs L0) |
| **HTTP/1.1 P16 2T (32c)** | `Layer-0 Kqueue (batch)` | **`1,318,550`** *(up to `1.48M`)* | **`458.8`** *(batch)* | **`589.8`** *(batch)* | **`622.6`** *(batch)* | `3,793` | **`0`** | 2T separate proactors; `amort_p50=28.7 µs`, `write_arms=0` |
| **HTTP/1.1 P16 2T (1c)** | `Layer-0 Kqueue (batch)` | **`711,270`** | **`17.4`** *(batch)* | **`57.3`** *(batch)* | **`65.5`** *(batch)* | `8,004` | **`0`** | 2T separate proactors; `amort_p50=1.09 µs`, `write_arms=0` |
| 90/10 Skewed Hot-Core | `Strict !Send TPC` | `129,249` | `6,291.5` | `12,058.6` | `12,058.6` | — | **`0`** | `stolen=0/1800` |
| 90/10 Skewed Hot-Core | `Idle Send Steal` | **`576,500`** | `1,703.9` | **`3,276.8`** | **`3,407.9`** | — | **`0`** | `stolen=1255/1800` (**`4.46×` QPS, `3.68×` lower p99**) |
| Tree-Sum (`16.7M` nodes) | `Sequential` / `Heartbeat` / `pthread` | `122` / **`441`** / `177` | `7,580` / **`2,007`** / `4,194` | `7,602` / **`2,490`** / `10,486` | — | — | **`0`** | **`3.59×`** vs Seq (`4` P-cores, `join_recurse`) |
| Parallel Quicksort (`262K`) | `Sequential` / `Heartbeat` / `pthread` | `68` / **`192`** / `90` | `13,639` / **`4,456`** / `8,389` | `16,777` / **`5,767`** / `16,253` | — | — | **`0`** | **`2.83×`** vs Seq (`4` P-cores, `join_recurse`) |

### 8.5 Honest Head-to-Head SOTA Comparison (Apple Silicon M1)

All SOTA baselines compiled from source on the same Apple M1 host (`clang++ -std=c++20 -O3`, `rustc -O`, `zig 0.17.1 -OReleaseFast`, `mojo build -O3`) and measured sequentially on an idle CPU:

| Workload | Perno Post-Stage-1 (`-O3`) | C++20 (`clang++ -O3`) | Rust (`rustc -O`) | Zig (`0.17.1 -OReleaseFast`) | Honest Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **ARM64 Fiber Switch** (21 callee-saved regs) | **`7.93 ns`** *(naked `pop.inline_asm`)* | `8.07 ns` | — | `7.97 ns` | **Beats C++20 & Zig** (was `14.94 ns`, `1.88×` faster) |
| **2T Cross-Core SPSC Stream (`B=16`)** | **`3.19–5.58 ns` (`179–313 M/s`)** | `3.25–4.89 ns` (`205–308 M/s`) | `3.21–3.35 ns` (`299–312 M/s`) | — | **Parity / peak win** vs C++20 & Rust (was `15.4 M/s`, `>15×` faster) |
| **2T Cross-Core SPSC RTT** | **`185.6–274.5 ns`** (`92.8–137.3 ns` 1-way) | `238.5–273.3 ns` | `254.5–272.6 ns` | — | **Parity / beats median** vs C++20 & Rust (M1 cluster variance noted) |
| **4-Core Tree-Sum (`16.7M` nodes)** | **`2.01 ms` p50 / `2.42–2.54 ms` avg** (`3.59–3.68×` Seq) | `2.54–2.82 ms` | `2.46–2.47 ms` | — | **Beats C++20 & Rust** (was `9.87–10.86 ms` = slower than Seq!) |
| **4-Core Quicksort (`262K` keys)** | **`4.46 ms` p50 / `5.18 ms` avg** (`2.83×` Seq) | `4.85–5.00 ms` | `4.24–5.22 ms` | — | **Beats C++20 p50, ties Rust** (was `12.04–14.73 ms`, `2.8×` faster) |
| **Fiber Spawn+Run+Recycle (20K, `alloc_spy`)** | **`41.1–41.8 ns/fiber`, `0` allocs** | — | — | — | **`>40×` speedup** + zero heap allocations (`1,700–2,037 ns`, `20K` allocs before) |
| **2T TCP Echo 64B (`32c`, `probe_03d`)** | **`p50=107.5–109.7 µs`, up to `225.6K QPS`** | `p50=115.5–118.9 µs` (`138K QPS`) | — | — | **Beats C++20 `kevent64`** (`BL-28`: `-9%` p50, lower p99) |
| **2T TCP Echo 1024B (`32c`, `probe_03d`)** | **`160K QPS`, `p50=111.5 µs`, `p99=548 µs`** | `137K QPS`, `p50=124.1 µs`, `p99=554 µs` | — | — | **Beats C++20 `kevent64` on all 3 metrics** (`BL-28`) |
| **2T TCP HTTP/1.1 P16 (`32c`, `127.0.0.1`)** | **`1.32M–1.48M QPS`** (`batch_p99=590–623 µs`) | `1.31M–1.32M QPS` (`p50=343–373 µs`) | — | — | **Matches / exceeds C++20 QPS** (`BL-28`, `0` allocs, `0` write arms) |

### 8.6 Seeded Fuzzer Suite (`bench/bench_fuzz.mojo`)

Compiled with `mojo build -O2 -I . bench/bench_fuzz.mojo` (`Xoshiro256**`, `12,000` ops per suite):
- **HTTP/1.1 & RESP Incremental Parser Fuzzer**: `12,000` chunk-split / malformed / pipelined iterations (`frames_parsed=30378`, `0` crashes/OOBs).
- **`RigtorpSpsc` State-Machine Fuzzer**: `12,000` single-thread + `12,000` 2-thread wraparound / partial-fill ops (`total=113637`, exact checksum invariant).
- **`TimingWheel` Oracle Fuzzer**: `12,000` random insert/cancel/overflow/advance steps (`timers_fired=1243`, exact `SortedOracle` deadline parity).
- **`SimProactor` Chaos DST Fuzzer**: `12,000` chaos ops (`500` seeds × `24` mixed net/disk/`BufLease`/cancel ops under `SimFaultConfig.chaos()`, `0` leaks).

### 8.7 End-to-End Platform & Hardware Execution Boundary

| Environment | Verified Live vs Cross-Target |
| :--- | :--- |
| **macOS Apple Silicon (`arm64-apple-darwin27.2.0`)** | Full native execution of `perno/sys/*`, `sync/*`, `mem/*`, `core/*`, `KqueueProactor`, `SimProactor` DST, `CoreShard`/`HeartbeatMonitor`/`Runtime`, `Fiber` (`pop.inline_asm` + `switch_aarch64_darwin.s`), `Io`/`Tcp`/`Udp`/`File`, `perno_gpu` standalone bridge, `bench-l0`, `bench-micro`, `bench-macro`, and `bench_fuzz`. |
| **Linux (`x86_64`, `aarch64`) & Windows (`x86_64`)** | Cross-compiled LLVM IR / assembly (`--emit=llvm`, `--emit=asm`), ABI `comptime assert` checks, Linux `IoUringProactor` 4-tier probe/fallback (`LD-3`) policy tests, and `.s` context-switch assembly verified on macOS; **live kernel `io_uring`/`epoll`/`IOCP` syscalls require a native Linux (5.15–6.15+) or Windows host**. |
| **MAX GPU Hardware (`max.gpu.host`)** | `perno_gpu` declares `max` inside `perno_gpu/pixi.toml` and tests its `HostBuffer`/`CompletionFlag` interface & `CoreShard` Step C bridge on Mojo-only hosts; **live GPU DMA / device execution requires a host with `max` GPU drivers/hardware**. |
