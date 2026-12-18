# Stackful Fibers, Zero-TLS Resilience & Deterministic Simulation Testing

Perno's Layer-1 fiber runtime delivers sequential `try` / `with` / loop control flow at **`17.423 ns`** (`17.208 ns` cooled) per spawn-run-recycle lifecycle (`7.25–7.40 ns` context switch) and **`220,107 QPS`** on 64-byte TCP echo—with **zero steady-state heap allocations (`alloc_spy == 0`)**, **zero ambient TLS (`LD-5`)**, real `StopToken` cancellation across resilience policies, fiber-native async synchronization, and **sub-millisecond deterministic simulation testing (DST)** over the exact same protocol code.

> **Related Guides:** [README](../README.md) · [Compatibility & Packaging](compatibility.md) · [Layer-0 P2300 & Linear Safety](layer0-p2300-and-linear-safety.md) · [Compute Pipelines & SIMD](compute-pipelines-and-simd.md) · [Memory, Packaging & GPU](memory-packaging-and-gpu.md) · [Benchmarks](benchmarks.md) · [DESIGN.md](../DESIGN.md)

---

## 1. Layer-1 Stackful Fibers & `Io` Ergonomics

### 1.1 Monomorphized `Io` Capability & Backends (`perno.io` + `perno.fiber`)

Following Locked Decision 5 (**`LD-5`: Zero Ambient TLS**), Perno never hides an event loop or fiber context in thread-local storage. Every async function accepts an explicit capability `mut io: I` (`I: Io`) in registers with zero vtable dispatch (or via 16-byte `perno.spi.AnyIo` when type-erasure across heterogeneous middleware/routes is needed). `trait Io(BufferRecycler)` refines `BufferRecycler` directly (so `lease^.release(io)` and `with lease^.scope(io) as data:` compile on any `I: Io`) and exposes a unified surface across every backend (`FiberIo`, `ProactorIo`, `EagerIo`, `AnyIo`, and `SimProactor` DST): `sleep(Duration)`, `io_sleep_with`, `yield_now()`, `worker()`, `io_shard_id()`, `io_now_ns()`, `async_op`, `async_op_stoppable`, `io_wall_now_ns()`, `io_fill_random(Span)`, `io_try_recv`, `io_poll_readable`/`io_poll_writable`, unified `io_{recv,send,writev,connect,tcp_connect}_with(..., timeout, stop_token)`, `io_fstat`, 4-arg `io_openat(dirfd, ...)`, dirfd `io_unlinkat(dirfd, rel_path, is_dir=False)`, `io_canonicalize`, structured task spawning (`io_spawn_raw` / `io_await_wait_node`), and socket/file hooks (`io_tcp_bind`, `io_accept_stoppable`).

| `Io` Implementation | Backing Engine | Concurrency | Best For |
| :--- | :--- | :---: | :--- |
| **`FiberIo[P = DefaultProactor]`** *(Recommended default)* | Stackful `Fiber` on `FiberExecutor[origin, P]` + `CoreShard[P]` | Full (`M:N` / `1:N` per shard, `supports_concurrency() == True`) | Network servers, RPC clients, structured `IoGroup` fan-out, resilience combinators, and DST |
| **`AnyIo`** *(`perno.spi`, 16 bytes)* | Static `global_constant` vtable over any concrete `I: Io` (`AnyIo.from_io(io)`) | Mirrors wrapped `I` (incl. `IoGroup`/`ScopedIoGroup` slab-backed spawn, `alloc_spy == 0`, full `SimProactor` DST) | Type-erased web routers, middleware, and framework boundaries that avoid monomorphization explosion while preserving DST |
| **`ProactorIo[origin, P = DefaultProactor]`** | Origin-tracked pump loop over `ref[origin] CoreShard[P]` / `P` | Cooperative task pump (`supports_concurrency() == True`) | Single-flow proactor drivers or tests without stackful fibers; handles `SEND_ZC` `WAIT_NOTIF`/`F_NOTIF` |
| **`EagerIo`** | Synchronous POSIX (`poll` + blocking syscalls) | None (`supports_concurrency() == False`; raises `IoError.CONCURRENCY_UNAVAILABLE` on `concurrent` / `io_spawn_raw` / `io_sleep_ns`) | Simple synchronous scripts; `async_op` rejects `StopAwareSender` at comptime and passes a pre-stopped `_EagerWaitOpReceiver` to prevent stack UAF |

### 1.2 Stack-Top `Fiber` Lifecycle, Origin Safety & Abandoned `async_op` Cleanup

```mermaid
flowchart LR
  C["Caller: exec.run_fiber(fn)"] -->|"1. StackPool.acquire() (0 allocs when warm)"| ST["64 KiB VirtualStack + Guard Page"]
  ST -->|"2. Embed Fiber CB at stack_top - sizeof(Fiber)"| ENT["_enter_new_fiber_impl (zero RAS drift)"]
  ENT -->|"3. Run fn(mut io: FiberIo)"| IO["I/O or Timer: WaitNode / TimerNode"]
  IO -->|"4. Suspend (switch_context 7.237 ns)"| LOOP["FiberExecutor single poll_and_wait loop"]
  LOOP -->|"5. Completion callback resumes header"| IO
  IO -->|"6. Return via _restore_context_impl (1-way)"| REC["StackPool.release() (lazy madvise)"]
```

Key architectural invariants in `perno/fiber/executor.mojo`:

- **Origin-tracked `FiberExecutor[origin, P = DefaultProactor]`**: Binds `ref[origin] shard` or `ref[origin] proactor` at compile time (`0 B` / `0 ns`), making Mojo ASAP destruction of the underlying `CoreShard` while the executor is alive a compile error.
- **Zero-alloc stack-top control block**: `Fiber` (`not Movable`, offset-0 `resume_header: IntrusiveOpHeader`, `PinnedSlot`-deferred cold contexts/timers) is placement-constructed directly at `(stack_top - size_of[Fiber]()) & ~align_mask` inside the pooled `64 KiB` `VirtualStack`—eliminating heap allocations per fiber (`alloc_spy == 0`).
- **Shard-persistent `StackPool` & cooperative `CoreShard.run_loop` integration**: `CoreShard` owns a persistent `StackPool` reused across `Runtime.run_fiber` / `spawn_fiber_on_shard` calls (zero `mmap`/`munmap` churn per call) and drives cooperative fibers directly inside `CoreShard.run_loop` with Dekker parking (removing any fixed polling sleep floor; sub-100µs cross-shard wakes).
- **One-line & unified `run_fiber[R, F]`**: Top-level `perno.run(entry, config=...)` starts a `Runtime`, executes a fiber, and shuts down cleanly in `finally`, while `perno.sim_run(entry, seed=..., faults=...)` runs deterministic `SimProactor` sessions with automatic end-of-run leak/FD invariant checks (`SimRunResult`). `FiberExecutor.run_fiber`, `Runtime.run_fiber`, and free-function `run_fiber(shard, fn)` all support `raises IoError`, `raises Error`, and non-raising closures returning any `R: Movable & Deinitable` via stack-pinned `_RunBoxRet*` boxes (`0` heap allocs).
- **Single-`poll_and_wait` idle loops**: `run_until_idle()` and `run_until_done()` drain all ready fibers before calling `proactor.poll_and_wait(next_deadline, wh)`, cutting `kevent64` syscalls by `~50%`.
- **Live fiber introspection, flamegraph FP linking & sanitizer hooks**: `exec.dump_fibers(writer)` / `exec.dump_fibers_to_string()` (and `Runtime.dump_diagnostics()`, `SIGUSR1` on-demand diagnostics, and `perno.introspect.dump_executor_fibers`) capture live `FiberSnapshot`s (`fiber_state_name`, `op_kind_name`, wait FD) with zero hot-path overhead. Opt-in `-D PERNO_FIBER_LINK_CALLER_FP=1` stitches the caller frame pointer onto each fiber's initial frame for continuous flamegraphs. Under `--sanitize address`, `perno/fiber/context.mojo` automatically enables `__sanitizer_start_switch_fiber` / `__sanitizer_finish_switch_fiber` (`asan_fiber_hooks_enabled()`), compiling to 0 instructions in normal builds.
- **Safe abandoned `async_op` teardown**: `FiberIo.async_op` wires a stack-local `StopSource` into `_FiberAsyncOpReceiver` (`StopTokenProvider`) and registers `Fiber.active_stop_src` (`0 ns` overhead on normal fibers). If a `FiberExecutor` is torn down with suspended fibers still alive, `__deinit__` marks each live fiber `FIBER_DONE`, fires `stop_src[].request_stop(self._wh)` + flushes/harvests proactor completions, cancels `io_timer`/`io_wait`, purges shard queues, and releases stacks with zero leaks or stack UAFs.

### 1.3 Structured Concurrency, Async I/O, Sync Primitives & Multi-Shard Orchestration

| API (`from perno import ...` / submodules) | Semantics & Safety Guarantee |
| :--- | :--- |
| **`IoGroup.for_io(io)`** (`TaskTracker`) & **`ScopedIoGroup`** (`with io.scope() as grp:`) | Infers `IoGroup[I]` automatically, allocates task boxes out of `CoreShard.slab` (`alloc_spy == 0` in steady state), moves `Arg: Movable & Deinitable` inline via `grp.spawn(io, arg^, handler)`, **reaps completed task slots in O(1)** (`reap_completed`, keeping memory O(active connections)), supports `set_max_concurrency(limit)` & `wait_one(io)`, and `ScopedIoGroup` cancels + drains all child fibers automatically on scope exit. Join manually with `grp^.wait_all(io)` / `close_and_wait(io)` / `wait_all_raising(io)`. |
| **`Deadline`** & **`IdleTracker` / `IdleEntry`** | Monotonic deadline calculations (`Deadline.after(io, dur)`) and O(1) intrusive LRU idle-connection eviction on `TimingWheel` (`register`, `touch`, `evict_expired`). |
| **`ClosingListener` (`ClosingTcpListener`)**, **`ClosingStream` (`ClosingTcpStream`)**, **`ClosingFile`**, **`ClosingTempFile`**, **`ClosingUdpSocket`**, **`ClosingUnixListener`/`Stream`**, **`ClosingPipe`** | Linear `not Deinitable` `with` guards created via `.closing(io)` (or `ClosingTempFile.create_at(io, dirfd, ...)`). `__enter__` returns a zero-cost `[]`-free forwarding view (`ListenerHandle`, `StreamHandle`, `FileHandle`, `TempFileHandle`, `UdpHandle`, `UnixStreamHandle`, `UnixListenerHandle`, `PipeHandle`; `Runtime.__enter__` returns `RuntimeHandle`) and `__exit__(deinit self)` unconditionally closes the FD (and `remove_file_at`-unlinks temp files unless persisted/taken via `.persist()`, `.into_parts()`, `.mark_persisted()`, or `.take_parts()`) on normal return, `break`, or `raise`. |
| **`RecvStream.next_scoped(io)`**, **`TcpStream.into_split(io)`**, **`*_with`**, **`write_chain_with`**, **`readv`/`writev`**, **`accept_resilient`**, **`SendTimeoutSender`** | `next_scoped(io)` yields `Optional[ScopedIoLease]` for zero-leak buffered loops; slab-backed `into_split(io)` (`SplittableStream`, `alloc_spy == 0`) splits full-duplex TCP into `OwnedReadHalf` + `OwnedWriteHalf` (`ClosingReadHalf`/`ClosingWriteHalf`); unified `connect_with`/`read_with`/`write_with`/`write_all_with`/`writev_with`/`write_chain_with` honor optional `Duration` + `StopToken` across every proactor; `TcpStream`/`Owned{Read,Write}Half`/`UnixStream` conform to `AsyncClose`, `AsyncRead`/`AsyncWrite`, `AsyncWriteVectored`; `accept_resilient(io, tok)` auto-retries transient `ECONNABORTED`/`EINTR` errors (`IoError.is_transient_accept_error()`). |
| **Streams, Wire Buffers & Middleware** (`perno.io.stream`, `perno.bytes`, `perno.service`) | Monomorphized `AsyncClose`/`SplittableStream`/`AsyncRead`/`AsyncWrite`/`AsyncBufRead`/`AsyncWriteVectored` + `BufReader` (`read_until`/`read_line` `max_bytes` OOM cap returning `IoError.NO_BUFS`)/`BufWriter`/`MemStream`; upgraded `perno.bytes` (`ImmPointer` `Bytes`, empty-slice slab release, single-atomic `begin_slice_batch`/`BytesBatch`, `try_mut`/`try_into_mut`, `Hashable`, `BytesMut: Writer`/`writable_spare_span`/`commit_written`/`reclaim_if_unique`/`split_to_batch`, `BytesSlabPool`, incremental-compaction `BufChain` with `pop_front()`, portable SIMD `validate_utf8`/`memchr`/`memrchr`/`find_crlf`/`find_crlf_crlf`/`find_subslice`/`ascii_to_lower`); canonical zero-vtable `perno.service` (`Service`/`Layer`/`MakeService`/`SharedMakeService`/`LayeredMakeService`/`Layer.layer_for_shard`/`Service.on_shard_shutdown`/conditional `Copyable`/`Send`/`Sync` combinators). |
| **IPv6, CIDR, Unix `SCM_RIGHTS`, Async DNS, Batch UDP, Async FS & Event-Driven Subprocesses** | `SockAddr` supports IPv4, IPv6 (`ipv6`, `ipv6_loopback`, `parse("[::1]:8080")`, zero-alloc extractors `ipv4_bits`/`ipv4_octets`/`ipv6_octets`/`unmap_ipv4`/`is_loopback`, `is_{ipv4,ipv6,ip}_literal()`), `AF_UNIX` (`SockAddr.unix`), and zero-alloc `std.net.SocketAddr` conversions, paired with `CidrRange` (`Send, Sync, TrivialRegisterPassable`, `parse`, `contains` unmapping `::ffff:a.b.c.d` by default, `contains_ipv4`/`contains_ipv6`, `alloc_spy == 0`); `UnixListener`/`UnixStream` (`AsyncWriteVectored`, `*_with`, `SCM_RIGHTS` FD passing `send_fd`/`recv_fd`/`send_fds`/`recv_fds` + `MSG_CTRUNC` cleanup); pure-async RFC 1035 UDP/TCP + LRU TTL-cached `AsyncDnsResolver` (`resolve_with`) & `BlockingFilePool` `resolve_host`/`resolve_host_with`/`connect_host`; native proactor `UdpSocket` (`RecvFromSender`/`SendToSender`, Linux `recvmmsg`/`sendmmsg` batch UDP, IPv6 dispatch, multicast/broadcast); `File` + native `io_uring` path SQEs & `BlockingFilePool` async FS (`OpenOptions.{exclusive,with_exclusive,with_create_new,create_new(0o600),with_no_follow,with_directory}`, TOCTOU-free `File.{open_dir,open_at,open_dir_at,create_unique_at}`, linear `ClosingTempFile`, dirfd `remove_file_at`/`remove_dir_at`, `File.metadata` via `io_fstat`, off-reactor `canonicalize(io, path)`, `read_dir`, bounded `sendfile_to` with `timeout` & `StopToken`); event-driven async subprocesses (`Command`, `Child` via `pidfd_open`/`EVFILT_PROC`, `AsyncPipe`, native `enum Stdio`, non-blocking `async_stdin`/`async_stdout`/`async_stderr`). |
| **Shard-Local `LocalRc`, `TimeoutStopGuard`, `SpinLock`, Sync Primitives & `Interval`** (`perno`, `perno.spi`, `perno.sync`) | Zero-atomic `!Send !Sync` `LocalRc[T]` (compile-fail guarded) for shard-local shared state; stack-pinned `TimeoutStopGuard` chaining `TimingWheel` deadlines with outer `StopToken`s; `SpinLock` (`perno.spi`); cross-shard & fiber-aware `AsyncSemaphore`, `AsyncMutex`, `AsyncRwLock`, `Notify`, `Watch`, `Broadcast`, `BoundedChannel`, `OneshotChannel` plus zero-atomic single-shard `Local*` variants; drift-free `Interval` with native `enum MissedTickBehavior` (`BURST`/`DELAY`/`SKIP`). |
| **Multi-Shard Servers, OS Signals, Diagnostics, Fairness & Graceful Drain** (`perno.sched`, `perno.spi`) | Generalized `ShardedTcpListener`/`ShardTcpAcceptor`/`ClosingShardTcpAcceptor` (Linux `SO_REUSEPORT` port-0 `Notify` barrier + macOS Shard-0 `RigtorpSpsc` FD handoff), `rt.start_serving_all_shards` / 5-arg `serve_all_shards` (yielding `(TcpStream, SockAddr)`) / `serve_service_all_shards` (`MakeService.make_service(shard_idx)` + `on_shard_shutdown` after connection drain), `MultiShardStopSource`, native `SignalWatcher` (`EVFILT_SIGNAL` / `signalfd`, `RuntimeConfig(enable_signal_handler=True)`), `Runtime.dump_diagnostics()` + `enable_sigusr1_diagnostics()`, `RuntimeLimits` admission caps, `TaskPriority.{LATENCY, BACKGROUND}`, `250 µs` soft tick budget, `liveness_report`/`liveness_check`, two-phase `rt.drain(readiness_delay, drain_timeout) -> DrainOutcome` (dumping wedged fibers on timeout before teardown), and `SpawnBlocking*Sender` / `AsyncCompute*Sender` / `Io.submit_blocking` (`BlockingPoolHandle`). |

### 1.4 `StackPool` Guard Pages, Inline `64 KiB` + `256 KiB` Fast Paths, Lazy `madvise` & `sigaltstack` Diagnostics (`perno/fiber/stack_pool.mojo`)

- **Virtual memory layout & dual inline fast paths**: Each `VirtualStack` maps `FIBER_GUARD_PAGE_COUNT = 1` bottom page (`16 KiB` on Apple Silicon, `4 KiB` on Linux) plus usable stack (`64 KiB` `FIBER_STACK_USABLE_BYTES`, `256 KiB` `FIBER_STACK_MEDIUM_BYTES`, or `1 MiB` `FIBER_STACK_LARGE_BYTES`, `16 B`-aligned `stack_top`), protecting the guard page via `mprotect(base_ptr, guard_sz, PROT_NONE)`. Both `64 KiB` and `256 KiB` stacks run on inline `@inline(.always)` acquire/release fast paths so TLS/HTTP/web connection fibers (`256 KiB`) achieve zero-syscall reuse.
- **Lazy `madvise` reclamation**: `StackPool` maintains warm caches up to `DEFAULT_WARM_STACK_WATERMARK = 16` (with an independently configurable `warm_watermark_256k: Int = -1`, defaulting to `warm_watermark` instead of a hard cap of 8). `release(stack)` performs **zero syscalls** while cached count stays below the warm watermark; above it, cold `_stack_pool_release_slow` calls `madvise(MADV_FREE)` on macOS or `madvise(MADV_DONTNEED)` on Linux (`reclaim_excess()` is also available explicitly).
- **Signal-safe overflow diagnostics**: `setup_thread_sigaltstack()` configures a per-thread alternate signal stack (`SIGSTKSZ_BYTES`: `131072` on macOS, `32768` on Linux), and `install_fiber_signal_handler()` installs an `SA_ONSTACK | SA_SIGINFO` handler for `SIGSEGV` and `SIGBUS` (exposed via `exec.ensure_sigaltstack_installed()`). Active `[guard_lo, guard_hi)` and `stack_top` ranges are tracked in a lock-free atomic `_GuardRegistry` (`MAX_TRACKED_STACK_GUARDS = 1024`), allowing the fault handler to emit `PERNO FIBER STACK OVERFLOW: sig=... fault_addr=0x... guard=[0x..., 0x...) stack_top=0x...` using strictly async-signal-safe `write(2, ...)` before `_exit(139)`.

### 1.5 Dual Context Switch Engine (`LD-2`: `pop.inline_asm` + `.s` DWARF CFI Oracle)

Perno enforces Locked Decision 2 (`LD-2`) in `perno/fiber/context.mojo` and `perno/fiber/asm/`:

1. **Default Pure-Mojo Path (`PERNO_FIBER_USE_ASM_ORACLE == False`)**:
   - Uses `@inline(.never)` `__mlir_op.pop.inline_asm` with explicit ABI register pinning (`{x0},{x1}` on ARM64; `{rdi},{rsi}` on x86_64 SysV) and `"memory"` clobber.
   - **`FiberContextArm64` (`176 B`, align `8`)**: Saves/restores all 21 callee-saved registers (`x19..x28`, `fp`/`x29`, `lr`/`x30`, `sp`, `d8..d15` on 16B boundaries) and **never touches `x18`** (Darwin platform register).
   - **`FiberContextX86_64` (`64 B`, align `8`)**: Saves/restores `rbx, rbp, r12..r15, rsp, rip`.
   - **Naked direct-`ret` & zero-RAS-drift entry/exit (`-O1`+ without sanitizers/FP/PAC)**: `_switch_context_impl` uses `isStackAligned=False` (zero prologue/epilogue, verified by CI ASM zero-prologue checks in `tests/test_cross_compile.mojo`) ending in RAS/RSB-friendly `ret` (ARM64) or `pushq 0x38(%rsi); retq` (x86_64). First-time entry uses `_enter_new_fiber_impl` (`br x2` / `jmpq *%rdx`, zero `init_context` stores, zero RAS push), paired with one-way tail-called `_restore_context_impl` (zero dead-fiber saves, 100% RAS prediction hit rate). At `-O0`, under ASan/TSan/UBSan, or when frame-pointer/PAC/caller-FP linking (`-D PERNO_FIBER_LINK_CALLER_FP=1`) is enabled, Perno automatically falls back to frame-safe `_inline_asm_aligned`.
2. **External `.s` Oracle Path (`-D PERNO_FIBER_USE_ASM_ORACLE=1`)**:
   - Calls `perno_fiber_switch` / `perno_fiber_trampoline` backed by `perno/fiber/asm/switch_aarch64_darwin.s`, `switch_aarch64_linux.s`, and `switch_x86_64_sysv.s` with full `.cfi_startproc` / `.cfi_def_cfa` / `.cfi_offset` / `.cfi_endproc` DWARF unwind metadata for debuggers and profilers.

### 1.6 Verified Layer-1 Fiber Performance (Apple M1, `-O3`, Mojo `1.3.0 (421b1046)`, `alloc_spy == 0`)

| Benchmark | Perno (`-O3`, Med) | Reference | Notes |
| :--- | :---: | :---: | :--- |
| **`FiberContext` Switch (ARM64 naked `pop.inline_asm`)** | **`7.169 ns`** (`7.103 ns` best) | `8.07–8.10 ns` (C++20) / `7.96–7.97 ns` (Zig) | Beats C++20 & Zig; preserves 21 regs (`0` ASan overhead when off) |
| **`FiberExecutor` Spawn+Run+Recycle (20K)** | **`24.665 ns/fiber`** (`24.654 ns` best) | — | Zero-RAS-drift direct entry + 1-way restore, `0` allocs |
| **TCP Echo 64B (64c) — Layer-1 `FiberIo`** | **`228,552 QPS`** (`296,017` peak) | `148,830 QPS` (POSIX 128 threads) | **`1.54×`** POSIX QPS, `0` allocs |
| **TCP Echo 1024B (64c) — Layer-1 `FiberIo`** | **`191,573 QPS`** (`291,286` peak) | `151,404 QPS` (POSIX 128 threads) | **`1.27×`** POSIX QPS, `0` allocs |
| **TCP Echo 65536B (32c) — Layer-1 `FiberIo`** | **`92,405 QPS`** (`112,207` peak) | `75,212 QPS` (POSIX 64 threads) | **`1.23×`** POSIX QPS, `0` allocs |

### 1.7 Runnable Example: Graceful Stoppable TCP Server (`IoGroup` + `Closing*` + `next_scoped` + `recv_timeout`)

```mojo
from std.testing import assert_equal

from perno import (
    Duration,
    FiberIo,
    IoError,
    IoGroup,
    SockAddr,
    StopSource,
    StopToken,
    TcpListener,
    TcpStream,
)
from perno.spi import CoreShard, FiberExecutor


def main() raises:
    var shard = CoreShard()
    var exec = FiberExecutor(shard)

    def _demo(mut io: FiberIo[]) raises -> Int:
        with TcpListener.bind(io, SockAddr.localhost(0)).closing(io) as listener:
            var addr = listener[].local_addr()
            var stop_src = StopSource()
            var srv_grp = IoGroup.for_io(io)
            var echoed = 0

            def _accept_loop(
                mut sio: FiberIo[], var tok: StopToken
            ) raises {var listener, mut echoed}:
                # Use structured `with sio.scope() as conn_grp:` — completed
                # task slots are automatically reaped in O(1) as new connections
                # arrive, keeping memory O(active connections), and all children
                # are canceled + drained automatically on scope exit.
                with sio.scope() as conn_grp:
                    while True:
                        var stream: TcpStream
                        try:
                            stream = listener[].accept_stoppable(sio, tok)
                        except err:
                            if (
                                err == IoError.STOPPED
                                or err == IoError.CANCELED
                            ):
                                break
                            raise err

                        def _handle_conn(
                            mut cio: FiberIo[],
                            var conn: TcpStream,
                        ) raises {mut echoed}:
                            with conn^.closing(cio) as c:
                                var rstream = c[].recv_stream()
                                while case .some(var chunk) = rstream.next_scoped(
                                    cio
                                ):
                                    with chunk^ as data:
                                        echoed += c[].send_all(cio, data)

                        conn_grp[].spawn(sio, stream^, _handle_conn)

            srv_grp.spawn(io, stop_src.token(), _accept_loop)

            with TcpStream.connect(io, addr).closing(io) as cli:
                _ = cli[].send_all(io, "hello-fiber")
                var rx = List[UInt8](length=11, fill=UInt8(0))
                var n = cli[].recv_timeout(io, Span(rx), Duration.ms(500))
                assert_equal(n, 11)
                assert_equal(StringSpan(unsafe_from_utf8=Span(rx)), "hello-fiber")

            _ = stop_src.request_stop(io.worker())
            srv_grp^.wait_all_raising(io)
            _ = stop_src
            return echoed

    assert_equal(exec.run_fiber(_demo), 11)
```

---

## 2. `perno.resilience` — Zero Ambient TLS (`LD-5`) & Real `StopToken` Cancellation

`perno.resilience` is an opt-in **Level 7b Option B** submodule (`0` imports from core `perno/`, `0` bytes when unused) providing matched resilience primitives for **both** Layer-0 P2300 Senders (`perno.resilience.senders`) and Layer-1 `Io` / `FiberIo` (`perno.resilience.io`).

### 2.1 Why Zero Ambient TLS (`LD-5`) Matters for Resilience

Libraries that propagate cancellation tokens through thread-local storage break when tasks suspend across fibers, migrate across shards, or nest multiple deadlines. In Perno:

- **Layer 0** propagates `StopToken` explicitly through `StopTokenProvider` on receivers and `OptionalStopSlot` inside `OperationState` (`0 B` / `0` stores when the receiver does not provide a token).
- **Layer 1** passes `mut io: I` and `stop_token: StopToken` explicitly in registers—never reading or mutating any thread-local global.

### 2.2 Why Cancellation Is Never Masked

A common resilience bug is catching a cancellation or outer deadline error inside a `fallback`, `recover`, `retry`, or `hedged_race` wrapper and accidentally launching fallback work (or retrying) after the caller has already canceled or timed out.

Perno enforces a strict **Cancellation Non-Masking Contract** across both Layer 0 and Layer 1:

- **`Retry` / `retry`**: Checks `stop_token.stop_requested()` before every attempt, cancels any in-flight `TimingWheel` backoff timer immediately when stopped, and **never** retries `set_stopped()` or `IoError.STOPPED`.
- **`Fallback` / `fallback`** & **`Recover` / `recover`**: Strictly propagate `set_stopped()`, `IoError.STOPPED`, and any active outer `StopToken` without invoking `secondary` or `handler`.
- **`Race` / `hedged_race`**: If the primary raises `IoError.STOPPED` (or outer stop fires), cancellation propagates immediately without launching the backup branch; when either branch wins, the slower branch is canceled via its explicit `StopToken` and drained/joined before return.

```mermaid
flowchart TD
  subgraph outer["Case A: Outer Deadline — Timeout(Fallback(slow, backup), 5ms)"]
    direction TB
    T1["Timeout 5ms fires -> child_stop.request_stop()"] --> P1["slow canceled -> set_stopped() / IoError.STOPPED"]
    P1 --> FB1["Fallback sees STOPPED / active outer stop"]
    FB1 -->|"NEVER runs backup!"| OUT1["Propagates TIMED_OUT / STOPPED"]
  end
  subgraph inner["Case B: Inner Deadline — Fallback(Timeout(slow, 5ms), backup)"]
    direction TB
    T2["Inner Timeout 5ms fires -> cancels slow"] --> ERR2["Inner Timeout emits IoError.TIMED_OUT (outer NOT stopped)"]
    ERR2 --> FB2["Fallback catches non-cancel TIMED_OUT"]
    FB2 -->|"Outer stop is False -> runs backup"| OUT2["backup succeeds -> Value"]
  end
```

### 2.3 Why Backoff Uses `TimingWheel` / `Io.sleep(Duration)` (Never OS Thread Blocking)

Calling OS `sleep()` inside a retry backoff stalls the entire thread-per-core shard (starving every sibling fiber and socket on that core) and makes virtual-time DST impossible. Instead:

- **Layer-0 `Retry`** schedules backoff delays as an embedded `SleepSender` directly on `WorkerHandle`'s 4-level `TimingWheel` (`0` heap allocations).
- **Layer-1 `retry`** waits via `sleep_stoppable(io, delay, stop_token)`, which suspends the fiber on `WithStopToken(SleepSender(delay), stop_token)` so cancellation wakes it immediately and `SimProactor` advances virtual time in microseconds without real wall-clock waiting.

---

## 3. Layer-0 Zero-Alloc Resilience Senders (`perno.resilience.senders`)

All Layer-0 resilience senders conform to `ComposableSender` (plugging straight into `|`, flat `&`, and `group(...)`), conditionally conform to `StopAwareSender` when their inner sender(s) do, use raw-pointer `@staticmethod` state-machine callbacks (zero `mut self` `noalias` aliasing on synchronous completion), and execute with **`alloc_spy == 0`**.

### 3.1 `RetryPolicy`, `JitteredRetryPolicy` & `RetryPredicate`

- **`RetryPolicy`** (`BackoffPolicy`, `TrivialRegisterPassable`, `Equatable`, `Writable`) sanitizes NaN/Inf/overflow (`max_attempts` clamped `>= 1`, backoff capped at `86,400 s`):
  - `RetryPolicy.immediate(max_attempts)` — zero backoff delay.
  - `RetryPolicy.fixed(max_attempts, backoff: Duration)` — constant delay between retries.
  - `RetryPolicy.exponential(max_attempts, initial_backoff, backoff_multiplier=2.0, max_backoff=Duration.secs(60))` — capped exponential backoff (`initial_delay()`, `next_delay(current)`).
- **`JitteredRetryPolicy` & native `enum JitterMode`** (`NONE`, `FULL`, `EQUAL`, `DECORRELATED`): Deterministic seedable jitter over `RetryPolicy` preventing thundering herds while staying 100% reproducible under `SimProactor` DST.
- **`RetryPredicate`**: `AlwaysRetry` (`every_error()`), `ClosureRetryPredicate`, and `retryable_io_error(err)` so callers retry only transient failures (`EAGAIN`, `ECONNRESET`, `ETIMEDOUT`, etc.) while short-circuiting permanent errors immediately.

### 3.2 Complete Layer-0 Resilience Sender & `SenderAdaptor` Pipe Reference

| Sender / Builder (`from perno.resilience import ...`) | Pipe `SenderAdaptor` (`sender \| ...`) | Linear `BufLease`? | Key Mechanics |
| :--- | :--- | :---: | :--- |
| **`Retry[S, F]`** / `retry_sender(factory, policy, [pred])` | *(factory-driven)* | Yes | Trampoline `_in_drive` loop survives 200+ sync attempts without stack overflow; `TimingWheel` `SleepSender` backoff with optional `JitteredRetryPolicy` & `RetryPredicate`; stops immediately on `StopToken` / `STOPPED` |
| **`Fallback[S1, S2]`** / `fallback_sender(p^, s^)` | **`fallback_to(secondary^)`** (`FallbackStage`) | Yes | Separate `PinnedSlot`s for primary & secondary; linear `FallbackStage` when `S2` is linear; never masks `set_stopped()` / `IoError.STOPPED` / active `StopToken` |
| **`Recover[S, E, V, F]`** / `recover_sender(s^, fn)` | **`recover_with(handler^)`** (`RecoverStage`) | Yes | Maps non-cancellation `S.Error -> S.Value`; never masks cancellation |
| **`Timeout[S]`** / `timeout_sender(s^, dur)` | **`timeout_after(dur)`** (`TimeoutStage`) | When `S: StopAwareSender` | Short-circuits pre-stopped outer token without starting `S`; `OptionalStopSlot` = `0 B` overhead for plain receivers; coexists cleanly with `perno.core.with_timeout` |
| **`AfterDelay[S]`** / `after_delay(s^, delay)` | **`delay_by(delay)`** (`AfterDelayStage`) | Yes | `SleepSender` prefix forwarding `StopToken`; skips starting `S` on early stop |
| **`Race[S1, S2]`** / `Race.hedged(...)` / `race_sender` / `hedged_race_sender` | **`race_with(s2^)`** / **`hedged_with(backup^, delay)`** (`RaceStage`) | `Deinitable` values | Immediate (`delay=0`) or hedged race: early primary win skips backup & cancels hedge timer; early primary failure launches backup immediately; cancels loser via `StopToken` & drains |
| **`HedgedSelect[S1, S2]`** / `hedged_select_sender` | *(delegates to `IoSelect`)* | `Deinitable` values | Heterogeneous hedged race built directly on `IoSelect[S1, AfterDelay[S2]]` returning `SelectValue[S1.Value, S2.Value]` |
| **`CircuitBreakerSender[S]`** / `circuit_breaker_sender(s^, breaker)` | **`with_circuit_breaker(breaker)`** (`CircuitBreakerStage`) | Yes | Native `enum CircuitState` (`CLOSED`/`OPEN`/`HALF_OPEN`), `CircuitBreakerConfig`, `CircuitBreakerTicket`; fast-fails while open, probes cleanly in half-open, never penalizes `STOPPED` |

### 3.3 Runnable Example: Zero-Alloc Layer-0 Resilience Pipeline on `CoreShard[SimProactor]`

```mojo
from std.testing import assert_equal, assert_true

from perno import Duration, IoError
from perno.spi import (
    CoreShard,
    Just,
    JustError,
    ProactorConfig,
    SimProactor,
    SleepSender,
    group,
    then,
)
from perno.resilience import (
    Retry,
    RetryPolicy,
    delay_by,
    fallback_to,
    hedged_with,
    recover_with,
    timeout_after,
)


def _tag_100(var _done: NoneType) -> Int:
    return 100


def _tag_200(var _done: NoneType) -> Int:
    return 200


def _recover_code(err: IoError) -> Int:
    return -Int(err.code)


def _sum_all(var t: Tuple[Int, Int, Int]) -> Int:
    return t[0] + t[1] + t[2]


def main() raises:
    var shard = CoreShard[SimProactor](
        shard_id=UInt16(0), config=ProactorConfig(seed=UInt64(42))
    )

    # Branch 1: 5s slow op timed out at 2ms -> falls back to Just(77)
    var b1 = (
        SleepSender(Duration.secs(5))
        | then(_tag_100)
        | timeout_after(Duration.ms(2))
        | fallback_to(Just(Int(77)))
    )

    # Branch 2: error mapped via recover_with (would never mask STOPPED!)
    var b2 = JustError[IoError, Int](IoError.CONNREFUSED) | recover_with(
        _recover_code
    )

    # Branch 3: hedged race — slow 5s primary hedged at 4ms by 1ms backup (wins with 200!)
    var b3 = (
        SleepSender(Duration.secs(5))
        | then(_tag_100)
        | hedged_with(
            SleepSender(Duration.ms(1)) | then(_tag_200), Duration.ms(4)
        )
    )

    # Flat `&` fan-out across all 3 resilience branches -> sum tuple
    var pipeline = (b1^ & b2^ & b3^) | then(_sum_all)
    var out = shard.block_on(pipeline^)

    assert_equal(out, 77 + (-Int(IoError.CONNREFUSED.code)) + 200)
    # Virtual clock jumped ~5ms (never waited 5s!) and leaked 0 timers/slabs:
    assert_true(shard.proactor_ref().virtual_now_ns < Duration.secs(1).as_ns())
    assert_true(shard.proactor_ref().verify_zero_leaks())
```

---

## 4. Layer-1 `Io` Resilience Helpers (`perno.resilience.io`)

For fiber and generic `def proto[I: Io](mut io: I)` code, `perno.resilience` provides ergonomic imperative helpers that accept `mut io: I` and an optional `stop_token: StopToken = StopToken()`:

| Helper (`from perno.resilience import ...`) | Signatures / Overloads | Implementation & Structured Concurrency Guarantee |
| :--- | :--- | :--- |
| **`sleep_stoppable`** | `(mut io, duration: Duration, stop_token = StopToken()) raises IoError` | Suspends on `WithStopToken(SleepSender(duration), stop_token)` on the shard `TimingWheel`; wakes immediately with `IoError.STOPPED` on stop |
| **`retry`** | 3 arities: `op(mut I, Int, StopToken)`, `op(mut I, StopToken)`, or `op(mut I)` | Runs up to `policy.max_attempts`; sleeps via `sleep_stoppable`; never retries `IoError.STOPPED` or active `stop_token` |
| **`fallback`** | 2 arities: `(mut I, StopToken)` or `(mut I)` | Runs `secondary` only on non-cancellation `IoError`; strictly re-raises `IoError.STOPPED` when stopped |
| **`recover`** | 2 arities: `(mut I, StopToken)` or `(mut I)` | Maps non-cancellation `IoError` via `handler(err) -> V`; never masks `IoError.STOPPED` or active `stop_token` |
| **`timeout`** | `(mut io, duration: Duration, op: def(mut I, StopToken) raises IoError -> V, stop_token = StopToken())` and generic-error `timeout[I, V, E](mut io, duration, op: def(mut I, StopToken) raises E -> V, timeout_error: E, stopped_error: E, stop_token = StopToken())` | Uses stack-pinned zero-alloc `TimeoutStopGuard` (chaining `TimingWheel` deadline + outer `StopToken` into a child `StopSource`)—zero heap allocations and zero extra fibers; works for both `IoError` and custom domain error types (`TlsError`, `HttpError`, `Rejection`) while distinguishing outer stop from deadline expiry |
| **`race`** & **`hedged_race`** | `(mut io, primary, backup, [hedge_delay], stop_token = StopToken())` | **Structured concurrency** over stack-pinned `_IoRaceShared[V]` + `_IoRaceBranchBox` + `WaitNode`s (`done1`, `done2`). Spawns branches via `io_spawn_raw`, cancels `hedge_stop` early if primary wins or fails, cancels losing branch via `branch_stop`, and **always joins** every spawned fiber via `io_await_wait_node` before stack-pinned boxes leave scope |
| **Sender Bridges** | `timeout_sender_io`, `race_senders`, `hedged_race_senders`, `hedged_select` | Awaits Layer-0 `Timeout`, `Race`, or `IoSelect[S1, AfterDelay[S2]]` directly inside any `Io` function with optional outer `StopToken` |
| **`circuit_breaker_call`** | `(mut io, mut breaker, op, [stop_token])` | Guards Layer-1 `Io` calls with `CircuitBreaker` (`CLOSED`/`OPEN`/`HALF_OPEN`) clocked via `io.io_now_ns()` (working identically under `AnyIo` & `SimProactor`), recording successes/failures without counting `IoError.STOPPED` against breaker health |
| **`TokenBucket` & `GcraRateLimiter`** | `check(now_ns, [cost/count]) -> RateLimitDecision`, `GcraRateLimiter.{remaining,reset_after_ns}(now_ns)`, `try_acquire(now_ns)`, `wait_time(now_ns)`, `acquire(io, [cost/count], [stop_token])` | Zero-alloc `Send, Sync` rate limiters returning single-pass `RateLimitDecision` (`{allowed, limit, remaining, retry_after_ns, reset_after_ns}`, `alloc_spy == 0`) and sleeping cooperatively on `TimingWheel` via `io.io_now_ns()` + `sleep_stoppable` |
| **`Bulkhead`** | `try_acquire(n)`, `acquire(io, n, [stop_token])`, `call(io, op, [stop_token])`, `try_call(io, op)` | Concurrency-isolation limiter built over `AsyncSemaphore` bounding in-flight requests per downstream dependency with cancel-safe permit release |

---

## 5. Deterministic Simulation Testing (`SimProactor` & `SimWorld`)

Perno brings TigerBeetle-style Deterministic Simulation Testing directly to Mojo async protocols via `SimProactor` and multi-node `SimWorld` (`perno/proactor/sim.mojo`)—**without writing mocks or duplicating protocol code**, and runnable in one line via `perno.sim_run`.

### 5.1 Write Once as `def proto[I: Io](mut io: I)`, Run Live AND Simulated

```mermaid
flowchart LR
  PROTO["Generic Protocol: def run_protocol[I: Io](mut io: I, ...)"]
  PROTO -->|"Monomorphize with FiberIo[DefaultProactor]"| LIVE["CoreShard() -> Kqueue / io_uring (0 extra insns!)"]
  PROTO -->|"Monomorphize with FiberIo[SimProactor]"| SIM["perno.sim_run / CoreShard[SimProactor](ProactorConfig(seed, sim_faults))"]
  SIM --> VNET["Virtual TCP/UDP/Unix/Pipe + Crash-Consistent FS + Xoshiro256** Faults"]
  SIM --> VCLK["Virtual Clock Jump + SimWorld Multi-Node Cluster (0 wall sleeps)"]
  SIM --> LEAK["assert_invariants() (slabs + BufLease refcounts + open FDs == 0)"]
```

- **Zero-cost production monomorphization**: Both `CoreShard` and `FiberExecutor` wire `SimProactor.virtual_now_ns` behind `@inline(.always)` `comptime if Self.P == SimProactor:`. Verified at `-O3` ARM64 ASM: **`DefaultProactor` emits `0` extra instructions (`10 vs 10` insns) and `0 ns` runtime overhead**.
- **Full virtual I/O, network chaos & crash-consistent storage**: `SimProactor` models virtual TCP, UDP (`virtual_udp_*`), Unix sockets (`virtual_unix_*`), pipes (`virtual_pipe_pair`), virtual wall-clock skew/jumps (`wall_now_ns`, `set_wall_clock_skew_ns`, `advance_wall_clock_jump`, exposed uniformly via `io.io_wall_now_ns()`), deterministic seeded `io.io_fill_random(...)`, virtual signal injection (`inject_signal`), directional network partitions & blackholes (`partition_fd`, `heal_partition`, `blackhole_fd`, `set_rx_buf_cap`), virtual symlinks & path resolution (`create_virtual_symlink`, `canonicalize_sim_path`, `O_DIRECTORY`/`O_NOFOLLOW`, `O_EXCL -> IoError.EXIST` across files/dirs/symlinks, dirfd `virtual_unlink_at`, `io_fstat`), and a **crash-consistent virtual filesystem** separating dirty page-cache writes from `submit_fsync`-committed durable sectors (`simulate_power_loss(tear_sectors=True)`, `crash_and_recover`, `durable_file_size`, `is_file_dirty`).

### 5.1b Runnable Example: `0.2.0` Foundation Primitives Under `sim_run` (`CidrRange`, `RateLimitDecision`, `ClosingTempFile`, `constant_time_eq`, `HdrLatencyHistogram`)

```mojo
from std.collections import Array
from std.testing import assert_equal, assert_false, assert_true

from perno import Duration, FiberIo, File, SockAddr, sim_run
from perno.introspect import HdrLatencyHistogram
from perno.resilience import GcraRateLimiter, RateLimitDecision, TokenBucket
from perno.spi import (
    CidrRange,
    ClosingTempFile,
    SimProactor,
    constant_time_eq,
    create_dir,
    remove_file_at,
    secure_zero,
)


def main() raises:
    def _v02_demo(mut io: FiberIo[SimProactor]) raises -> Int:
        assert_equal(io.io_shard_id(), 0)

        # Zero-alloc CIDR matching (unmaps ::ffff:a.b.c.d by default)
        var cidr = CidrRange.parse("10.0.0.0/8")
        assert_true(cidr.contains(SockAddr.parse("[::ffff:10.1.2.3]:443")))

        # Single-pass rate-limit decision over virtual io.io_now_ns()
        var gcra = GcraRateLimiter.from_interval(Duration.ms(10), burst=2)
        var d1: RateLimitDecision = gcra.check(io.io_now_ns())
        assert_true(d1.allowed)
        assert_equal(d1.remaining, 1)
        var tb = TokenBucket(100.0, 2.0, start_ns=io.io_now_ns())
        assert_true(tb.check(io.io_now_ns()).allowed)

        # Compiler-barriered constant-time comparison & zeroization
        var k1 = Array[UInt8, 16](fill=UInt8(0x5A))
        var k2 = Array[UInt8, 16](fill=UInt8(0x5A))
        assert_true(constant_time_eq(Span(k1), Span(k2)))
        secure_zero(Span(k1))
        assert_equal(Int(k1[0]), 0)

        # Prometheus-ready HDR latency sum & cumulative bucket query
        var hist = HdrLatencyHistogram()
        hist.record_ns(UInt64(500))
        assert_equal(hist.sum_ns(), UInt64(500))
        assert_equal(hist.count_le_ns(UInt64(500)), UInt64(1))

        # TOCTOU-free O_EXCL temp files + linear ClosingTempFile
        create_dir(io, "/spool", 0o700)
        with File.open_dir(io, "/spool").closing(io) as d:
            var f, rel = File.create_unique_at(io, d.fd(), "part_")
            f^.close(io)
            remove_file_at(io, d.fd(), rel)
            with ClosingTempFile.create_at(io, d.fd(), "tmp_") as tmp:
                _ = tmp.write_all_at(io, 0, "ephemeral")
        return 1

    var res = sim_run(_v02_demo, seed=UInt64(42), strict_fds=True)
    assert_equal(res.value, 1)
    assert_true(res.zero_leaks)
    assert_equal(res.open_fds, 0)
```

### 5.2 Fault Injection (`SimFaultConfig`, Swarm Testing, Flight Recorder & Shrinkers)

`SimProactor` uses a deterministic `Xoshiro256StarStar` PRNG seeded via `ProactorConfig(seed=..., sim_faults=SimFaultConfig(...))` (with environment replay via `PERNO_DST_SEED` / `PERNO_DST_FAULT_MASK` and `read_dst_seed()` / `read_dst_fault_mask()` in `perno.proactor.sim`):

| `SimFaultConfig` Field | Default | `SimFaultConfig.chaos()` | Simulated Kernel Behavior |
| :--- | :---: | :---: | :--- |
| `short_io_pct` | `0` | `35` | Truncates `recv` / `send` / file reads & writes to partial byte counts |
| `reorder_pct` | `0` | `40` | Reorders completion delivery timestamps across in-flight operations |
| `enobufs_pct` | `0` | `15` | Injects `-ENOBUFS` on buffered receives |
| `delayed_notif_pct` | `0` | `75` | Delays `SEND_ZC` `IORING_CQE_F_NOTIF` notifications |
| `cancel_race_pct` | `0` | `30` | Races `submit_cancel` against in-flight completions (sometimes cancel wins with `-ECANCELED`, sometimes completion wins) |
| `buf_inc_pct` | `0` | `25` | Simulates `IOU_PBUF_RING_INC` incremental buffer consumption (`IORING_CQE_F_BUF_MORE`) |
| `udp_loss_pct` / `udp_dup_pct` | `0` / `0` | `0` *(active in `.swarm(seed)`)* | Drops or duplicates virtual UDP datagrams |
| `reset_pct` / `connect_fail_pct` | `0` / `0` | `0` *(active in `.swarm(seed)`)* | Injects TCP `ECONNRESET` resets and transient `ECONNREFUSED` connects |
| `tail_spike_pct` / `tail_spike_max_ns` | `0` / `0` | `0` *(active in `.swarm(seed)`)* | Injects bimodal virtual latency tail spikes |
| `enospc_pct` / `eio_pct` | `0` / `0` | `0` *(active in `.swarm(seed)`)* | Injects filesystem `ENOSPC` / `EIO` faults on writes & `fsync` |
| `sched_shuffle_pct` / `rx_buf_cap` | `0` / `0` | `0` *(active in `.swarm(seed)`)* | Randomizes event/node step order and enforces bounded virtual TCP receive windows |
| `dns_nxdomain_pct` / `dns_failover_pct` (`FAULT_DNS`) | `0` / `0` | `0` *(configurable via `SimProactor` DNS records)* | Injects deterministic virtual DNS `NXDOMAIN`, latency, and primary-IP failover faults |
| `min_delay_ns` / `max_delay_ns` | `1_000` / `50_000` | `500` / `100_000` | Virtual latency window sampled per operation |

Additional DST tooling in `perno.proactor.sim` & `perno.sched.sim_world`:
- **Swarm testing (`SimFaultConfig.swarm(seed)`)**: Derives a deterministic subset of the 15 fault classes (`fault_mask`) per seed so long DST campaigns explore diverse fault combinations rather than masking bugs with all faults on at once.
- **Flight recorder & fault shrinkers**: `SimFlightRecorder` captures a ring of recent virtual events formatted by `format_reproducer()` (printing `PERNO_DST_SEED=... PERNO_DST_FAULT_MASK=...`), while `shrink_fault_sequence` and `shrink_fault_mask` delta-debug failing fault subsets down to minimal reproducers.
- **Multi-node `SimWorld` & Multi-Shard `SimShardWorld`**: `SimWorld` coordinates multiple `SimProactor` nodes with `partition_nodes` / `heal_nodes` / `heal_all_nodes`, `send_cross_node`, shuffled `step()` / `run_until_idle()`, and `assert_all_invariants(strict_fds=True)`. `SimShardWorld` (`perno/sched/sim_world.mojo`) steps full `CoreShard[SimProactor]` reactors with deterministic virtual SPSC/MPSC cross-shard transit latency and virtual heartbeats.

### 5.3 Deterministic Virtual Clock Jumping & Leak Verification

When all fibers on a `SimProactor` shard are suspended waiting for I/O or timers, `SimProactor.poll_and_wait(timeout_ns, worker)` computes `earliest = min(deliver_at_ns)` across pending events and advances `virtual_now_ns` immediately to `min(earliest, virtual_now_ns + timeout_ns)` with **zero wall-clock sleeps**:

- **20 resilience DST seeds** (exercising jittered exponential retry backoffs, circuit breakers, rate limiters, 30s/10s/5s canceled timeouts, non-masking fallbacks, hedged races, and failover under `short_io_pct=40, reorder_pct=20`): complete in **`~0.3–0.8 ms` real wall time** (`tests/test_resilience.mojo`, `14/14`).
- **20 TCP + File protocol seeds × 5 simulated seconds** (`100` simulated seconds under `short_io_pct=60, reorder_pct=30`): complete in **`< 1 ms` real wall time** (`examples/dst_protocol_test.mojo`).
- **50 seeds × 5 simulated seconds + `SimWorld` / `SimShardWorld` + virtual DNS faults + crash-consistent storage + swarm/shrinker** (`tests/test_dst_sim.mojo`, `11/11`): complete in milliseconds with zero leaks.
- **Automated leak & timer assertions**:
  - `perno.sim_run(entry, seed=..., faults=...)` runs `entry` on `CoreShard[SimProactor]` + `FiberExecutor` and automatically invokes `assert_invariants(strict_fds=True)` (verifying `verify_zero_leaks()`, zero pending ops, and zero leaked virtual FDs) before returning `SimRunResult`.
  - Checking `sim_shard.proactor_ref().virtual_now_ns < Duration.secs(2).as_ns()` proves that canceled `30s` / `10s` timers were genuinely removed from the `TimingWheel` rather than silently left behind.

### 5.4 Runnable Example: One Generic Resilient Protocol Tested Live & Across 20 DST Seeds

```mojo
from std.testing import assert_equal, assert_false, assert_true

from perno import (
    Duration,
    FiberIo,
    IoError,
    IoGroup,
    SockAddr,
    StopToken,
    TcpListener,
    TcpStream,
)
from perno.spi import (
    CalibratedClock,
    CoreShard,
    FiberExecutor,
    Io,
    ProactorConfig,
    SimFaultConfig,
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


def run_resilient_protocol[I: Io](mut io: I) raises -> Tuple[Int, Int, Int]:
    """One unmodified generic protocol executed live AND under SimProactor DST."""
    # 1. Virtual/live TCP echo with short-I/O-safe `send_all` & `recv_exact`
    var echoed = 0
    with TcpListener.bind(io, SockAddr.localhost(0)).closing(io) as listener:
        var addr = listener[].local_addr()
        var grp = IoGroup.for_io(io)

        def _server(mut sio: I) raises {var listener, mut echoed}:
            with listener[].accept(sio).closing(sio) as conn:
                var rx = List[UInt8](length=9, fill=UInt8(0))
                conn[].recv_exact(sio, Span(rx))
                echoed = conn[].send_all(sio, Span(rx))

        def _client(mut cio: I) raises {imm addr}:
            cio.yield_now()
            with TcpStream.connect(cio, addr).closing(cio) as cli:
                _ = cli[].send_all(cio, "PERNO-DST")
                var reply = List[UInt8](length=9, fill=UInt8(0))
                cli[].recv_exact(cio, Span(reply))
                assert_equal(StringSpan(unsafe_from_utf8=Span(reply)), "PERNO-DST")

        grp.spawn(io, _server)
        grp.spawn(io, _client)
        grp^.wait_all_raising(io)

    # 2. Exponential retry succeeding on attempt 3 (0ms -> 10ms -> 20ms)
    var tries = 0

    def _flaky(
        mut sio: I, attempt: Int, tok: StopToken
    ) raises IoError {mut tries} -> Int:
        tries += 1
        if attempt < 2:
            raise IoError.CONNREFUSED
        return 100 + attempt

    var r_val = retry(
        io,
        RetryPolicy.exponential(4, Duration.ms(10), 2.0, Duration.ms(50)),
        _flaky,
    )

    # 3. Hedged race: backup fires at 15ms, wins in 5ms, cancels 30s primary!
    var primary_canceled = False

    def _slow_primary(
        mut sio: I, tok: StopToken
    ) raises IoError {mut primary_canceled} -> Int:
        try:
            sleep_stoppable(sio, Duration.secs(30), tok)
            return 1
        except err:
            if err == IoError.STOPPED:
                primary_canceled = True
            raise err

    def _fast_backup(mut sio: I, tok: StopToken) raises IoError -> Int:
        sleep_stoppable(sio, Duration.ms(5), tok)
        return 888

    var h_val = hedged_race(io, _slow_primary, _fast_backup, Duration.ms(15))
    assert_true(primary_canceled)

    # 4. Outer timeout cancels fallback primary cleanly (backup never runs!)
    var backup_ran = False
    var saw_tmo = False
    try:

        def _outer(
            mut sio: I, tok: StopToken
        ) raises IoError {mut backup_ran} -> Int:
            def _hang(mut pio: I, ptok: StopToken) raises IoError -> Int:
                sleep_stoppable(pio, Duration.secs(30), ptok)
                return 1

            def _never(
                mut pio: I, ptok: StopToken
            ) raises IoError {mut backup_ran} -> Int:
                backup_ran = True
                return 2

            return fallback(sio, _hang, _never, tok)

        _ = timeout(io, Duration.ms(10), _outer)
    except err:
        saw_tmo = err == IoError.TIMED_OUT
    assert_true(saw_tmo)
    assert_false(backup_ran)

    return (echoed, r_val, h_val)


def main() raises:
    # A. Run live on DefaultProactor (kqueue / io_uring):
    var live_shard = CoreShard()
    var live_exec = FiberExecutor(live_shard)

    def _live_entry(mut io: FiberIo[]) raises -> Tuple[Int, Int, Int]:
        return run_resilient_protocol(io)

    var live_out = live_exec.run_fiber(_live_entry)
    assert_equal(live_out[0], 9)
    assert_equal(live_out[1], 102)
    assert_equal(live_out[2], 888)

    # B. Run the EXACT SAME protocol across 20 deterministic fault-injected seeds:
    var faults = SimFaultConfig(
        short_io_pct=UInt8(60),
        reorder_pct=UInt8(30),
        min_delay_ns=UInt64(500),
        max_delay_ns=UInt64(5_000),
    )
    var clock = CalibratedClock()
    var t0 = clock.now_ns()

    for seed_idx in range(20):
        var cfg = ProactorConfig(
            seed=UInt64(8000 + seed_idx), sim_faults=faults
        )
        var sim_shard = CoreShard[SimProactor](shard_id=UInt16(0), config=cfg)
        var sim_exec = FiberExecutor(sim_shard)

        def _sim_entry(
            mut io: FiberIo[SimProactor],
        ) raises -> Tuple[Int, Int, Int]:
            return run_resilient_protocol(io)

        var sim_out = sim_exec.run_fiber(_sim_entry)
        assert_equal(sim_out[0], 9)
        assert_equal(sim_out[1], 102)
        assert_equal(sim_out[2], 888)
        # Canceled 30s timers never leaked into virtual clock!
        assert_true(
            sim_shard.proactor_ref().virtual_now_ns < Duration.secs(1).as_ns()
        )
        assert_true(sim_shard.proactor_ref().verify_zero_leaks())

    var wall_ms = Float64(clock.now_ns() - t0) / 1_000_000.0
    assert_true(wall_ms < 100.0)
```

---

## Behavioral Notes & Best Practices

- **Prefer `IoGroup.spawn(io, arg^, handler)` in loops**: Moving `TcpStream`, `OneshotSender`, `StopToken`, or loop counters into `spawn`'s `arg^` parameter avoids closure-capture aliasing and Mojo ASAP stack reuse before `wait_all` / `wait_all_raising`.
- **Always pair `Closing*` guards with `with`**: `ClosingListener`, `ClosingStream`, `ClosingFile`, and `ClosingUdpSocket` are `not Deinitable`—dropping them outside a `with` block is a compile error, guaranteeing zero FD leaks across `raise` paths.
- **Keep `StopSource` alive until child tasks join**: When spawning a fiber that holds a `StopToken` (`srv_grp.spawn(io, stop_src.token(), ...)`), keep `stop_src` live past `srv_grp^.wait_all_raising(io)` (e.g., `_ = stop_src` after joining) so Mojo ASAP destruction does not reclaim `stop_src` while a child still references it.
- **Pass `stop_token` through every nested resilience layer**: Because Perno has zero ambient TLS (`LD-5`), explicitly forwarding `tok` from `timeout(..., _op)` into inner `sleep_stoppable`, `retry`, `fallback`, `recover`, or `hedged_race` ensures outer deadlines cancel inner operations immediately.
- **Debugging fiber stack overflows**: Call `exec.ensure_sigaltstack_installed()` on worker startup to get deterministic stderr guard-page overflow diagnostics instead of silent process crashes, and build with `-D PERNO_FIBER_USE_ASM_ORACLE=1` (linked with `pixi run build-fiber-asm`) whenever full DWARF `.cfi_*` stack unwinding in `lldb`/`gdb` is desired.

---

## See Also

- [README](../README.md) — Quickstarts, runnable examples (`examples/tcp_echo.mojo`, `examples/rpc_timeout_cancel.mojo`, `examples/dst_protocol_test.mojo`, `examples/ergonomic_pipelines.mojo`), and full benchmark highlights
- [Layer-0 P2300 & Linear Safety](layer0-p2300-and-linear-safety.md) — Layer-0 zero-vtable senders, `|` / flat `&` / `group` algebra, `StopToken`/`OptionalStopSlot`, and linear `not Deinitable` `BufLease`/`InFlightOp`
- [Compute Pipelines & SIMD](compute-pipelines-and-simd.md) — Heartbeat fork-join, standalone `perno_compute.pipeline` DAGs, `comptime_run`, Mermaid/DOT introspection, zero-cost `Tracing`, and register-fused `perno_compute.simd`
- [Memory, Packaging & GPU](memory-packaging-and-gpu.md) — Hybrid `SlabAllocator[STATS]`, `TimingWheel`/`CalibratedClock`, cross-platform proactors, `pixi-build-mojo`/`.mojoc` packaging, and optional last-layer `perno_gpu`
- [DESIGN.md](../DESIGN.md) — Full living architecture specification, ABI tables, and optimization history
