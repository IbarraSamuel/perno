# Stackful Fibers, Zero-TLS Resilience & Deterministic Simulation Testing

Perno's Layer-1 fiber runtime delivers sequential `try` / `with` / loop control flow at **`16.833 ns`** per spawn-run-recycle lifecycle and **`214,595 QPS`** on 64-byte TCP echo—with **zero steady-state heap allocations (`alloc_spy == 0`)**, **zero ambient TLS (`LD-5`)**, real `StopToken` cancellation across resilience policies, and **sub-millisecond deterministic simulation testing (DST)** over the exact same protocol code.

> **Related Guides:** [README](../README.md) · [Layer-0 P2300 & Linear Safety](layer0-p2300-and-linear-safety.md) · [Compute Pipelines & SIMD](compute-pipelines-and-simd.md) · [Memory, Packaging & GPU](memory-packaging-and-gpu.md) · [DESIGN.md](../DESIGN.md)

---

## 1. Layer-1 Stackful Fibers & `Io` Ergonomics

### 1.1 Monomorphized `Io` Capability & Backends (`perno.io` + `perno.fiber`)

Following Locked Decision 5 (**`LD-5`: Zero Ambient TLS**), Perno never hides an event loop or fiber context in thread-local storage. Every async function accepts an explicit capability `mut io: I` (`I: Io`) in registers with zero vtable dispatch. `trait Io(BufferRecycler)` refines `BufferRecycler` directly (so `lease^.release(io)` and `with lease^.scope(io) as data:` compile on any `I: Io`) and exposes `sleep(Duration)`, `yield_now()`, `worker()`, `async_op`, structured task spawning (`io_spawn_raw` / `io_await_wait_node`), and monomorphized socket/file hooks (`io_tcp_bind`, `io_tcp_connect`, `io_file_open`, `io_recv_timeout`, `io_accept_stoppable`).

| `Io` Implementation | Backing Engine | Concurrency | Best For |
| :--- | :--- | :---: | :--- |
| **`FiberIo[P = DefaultProactor]`** *(Recommended default)* | Stackful `Fiber` on `FiberExecutor[origin, P]` + `CoreShard[P]` | Full (`M:N` / `1:N` per shard, `supports_concurrency() == True`) | Network servers, RPC clients, structured `IoGroup` fan-out, resilience combinators, and DST |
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
- **Unified `run_fiber[R, F]`**: Both `FiberExecutor.run_fiber`, `Runtime.run_fiber`, and free-function `run_fiber(shard, fn)` support `raises IoError`, `raises Error`, and non-raising closures returning any `R: Movable & Deinitable` via stack-pinned `_RunBoxRet*` boxes (`0` heap allocs).
- **Single-`poll_and_wait` idle loops**: `run_until_idle()` and `run_until_done()` drain all ready fibers before calling `proactor.poll_and_wait(next_deadline, wh)`, cutting `kevent64` syscalls by `~50%`.
- **Safe abandoned `async_op` teardown**: `FiberIo.async_op` wires a stack-local `StopSource` into `_FiberAsyncOpReceiver` (`StopTokenProvider`) and registers `Fiber.active_stop_src` (`0 ns` overhead on normal fibers). If a `FiberExecutor` is torn down with suspended fibers still alive, `__deinit__` marks each live fiber `FIBER_DONE`, fires `stop_src[].request_stop(self._wh)` + flushes/harvests proactor completions, cancels `io_timer`/`io_wait`, purges shard queues, and releases stacks with zero leaks or stack UAFs.

### 1.3 Structured Concurrency & Linear Resource Guards

| API (`from perno import ...`) | Semantics & Safety Guarantee |
| :--- | :--- |
| **`IoGroup.for_io(io)`** + **`grp.spawn(io, arg^, handler)`** | Infers `IoGroup[I]` automatically and moves `Arg: Movable & Deinitable` (`TcpStream`, `OneshotSender`, `File`, loop indices, `addr.copy()`) inline inside the existing task box (`0` extra allocs, `0` loop-capture aliasing). Join with `grp^.wait_all(io)` (`raises IoError`) or `grp^.wait_all_raising(io)` (`raises Error`). |
| **`ClosingListener`** / **`ClosingStream`** / **`ClosingFile`** / **`ClosingUdpSocket`** | Linear `not Deinitable` `with` guards created via `.closing(io)`. `__enter__` returns a `MutPointer` (`__accesses(none io_origin)`) and `__exit__(deinit self)` unconditionally closes the FD on normal return, `break`, or `raise`. |
| **`RecvStream.next_scoped(io)`** & **`next_or_eof(io)`** | `next_scoped(io)` yields `Optional[ScopedIoLease]` for zero-leak buffered loops (`while case .some(var chunk) = rstream.next_scoped(io): with chunk^ as data:`), automatically recycling the `BufLease` on `__exit__`/`__deinit__` and returning an empty `Span` after release. `next_or_eof(io)` yields raw linear `BufLease` directly. |
| **`TcpStream.recv_timeout(io, Span(buf), Duration)`** | Zero-alloc `TimingWheel` + `OptionalStopSlot` receive bounded by `Duration` (raises `IoError.TIMED_OUT` on expiry and cancels the in-flight socket op). |
| **`TcpListener.accept_stoppable(io, tok)`** | Accepts the next connection or raises `IoError.STOPPED` / `IoError.CANCELED` immediately when `StopToken` fires (enabling clean graceful shutdown). |
| **`OpenOptions` presets & `File` helpers** | `OpenOptions.read_only()`, `.write_create()`, `.read_write_create()`, `.append_create()`, `.with_mode(Int)`; `File.create(io, path)`, `File.open_read(io, path)`, and short-I/O-safe `write_all_at(io, offset, data)` / `read_exact_at(io, offset, Span(buf))`. |

### 1.4 `StackPool` Guard Pages, Lazy `madvise` & `sigaltstack` Diagnostics (`perno/fiber/stack_pool.mojo`)

- **Virtual memory layout**: Each `VirtualStack` maps `FIBER_GUARD_PAGE_COUNT = 1` bottom page (`16 KiB` on Apple Silicon, `4 KiB` on Linux) plus `FIBER_STACK_USABLE_BYTES = 65536` (`64 KiB`) usable stack (`16 B`-aligned `stack_top`), protecting the guard page via `mprotect(base_ptr, guard_sz, PROT_NONE)`.
- **Lazy `madvise` reclamation**: `StackPool` maintains a warm cache up to `DEFAULT_WARM_STACK_WATERMARK = 16` stacks. `release(stack)` performs **zero syscalls** while cached count stays below the warm watermark; above it, cold `_stack_pool_release_slow` calls `madvise(MADV_FREE)` on macOS or `madvise(MADV_DONTNEED)` on Linux (`reclaim_excess()` is also available explicitly).
- **Signal-safe overflow diagnostics**: `setup_thread_sigaltstack()` configures a per-thread alternate signal stack (`SIGSTKSZ_BYTES`: `131072` on macOS, `32768` on Linux), and `install_fiber_signal_handler()` installs an `SA_ONSTACK | SA_SIGINFO` handler for `SIGSEGV` and `SIGBUS` (exposed via `exec.ensure_sigaltstack_installed()`). Active `[guard_lo, guard_hi)` and `stack_top` ranges are tracked in a lock-free atomic `_GuardRegistry` (`MAX_TRACKED_STACK_GUARDS = 1024`), allowing the fault handler to emit `PERNO FIBER STACK OVERFLOW: sig=... fault_addr=0x... guard=[0x..., 0x...) stack_top=0x...` using strictly async-signal-safe `write(2, ...)` before `_exit(139)`.

### 1.5 Dual Context Switch Engine (`LD-2`: `pop.inline_asm` + `.s` DWARF CFI Oracle)

Perno enforces Locked Decision 2 (`LD-2`) in `perno/fiber/context.mojo` and `perno/fiber/asm/`:

1. **Default Pure-Mojo Path (`PERNO_FIBER_USE_ASM_ORACLE == False`)**:
   - Uses `@inline(.never)` `__mlir_op.pop.inline_asm` with explicit ABI register pinning (`{x0},{x1}` on ARM64; `{rdi},{rsi}` on x86_64 SysV) and `"memory"` clobber.
   - **`FiberContextArm64` (`176 B`, align `8`)**: Saves/restores all 21 callee-saved registers (`x19..x28`, `fp`/`x29`, `lr`/`x30`, `sp`, `d8..d15` on 16B boundaries) and **never touches `x18`** (Darwin platform register).
   - **`FiberContextX86_64` (`64 B`, align `8`)**: Saves/restores `rbx, rbp, r12..r15, rsp, rip`.
   - **Naked direct-`ret` & zero-RAS-drift entry/exit (`-O1`+ without ASan)**: `_switch_context_impl` uses `isStackAligned=False` (zero prologue/epilogue) ending in RAS/RSB-friendly `ret` (ARM64) or `pushq 0x38(%rsi); retq` (x86_64). First-time entry uses `_enter_new_fiber_impl` (`br x2` / `jmpq *%rdx`, zero `init_context` stores, zero RAS push), paired with one-way tail-called `_restore_context_impl` (zero dead-fiber saves, 100% RAS prediction hit rate). At `-O0` or under ASan, Perno automatically falls back to frame-safe `_inline_asm_aligned`.
2. **External `.s` Oracle Path (`-D PERNO_FIBER_USE_ASM_ORACLE=1`)**:
   - Calls `perno_fiber_switch` / `perno_fiber_trampoline` backed by `perno/fiber/asm/switch_aarch64_darwin.s`, `switch_aarch64_linux.s`, and `switch_x86_64_sysv.s` with full `.cfi_startproc` / `.cfi_def_cfa` / `.cfi_offset` / `.cfi_endproc` DWARF unwind metadata for debuggers and profilers.

### 1.6 Verified Layer-1 Fiber Performance (Apple M1, `-O3`, `alloc_spy == 0`)

| Benchmark | Perno (`-O3`) | Reference | Notes |
| :--- | :---: | :---: | :--- |
| **`FiberContext` Switch (ARM64 naked `pop.inline_asm`)** | **`7.237 ns`** | `8.07–8.10 ns` (C++20) / `7.96–7.97 ns` (Zig) | Beats C++20 & Zig; preserves 21 regs |
| **`FiberExecutor` Spawn+Run+Recycle (20K)** | **`16.833 ns/fiber`** | — | Zero-RAS-drift direct entry + 1-way restore, `0` allocs |
| **TCP Echo 64B (64c) — Layer-1 `FiberIo`** | **`214,595 QPS`** (`p99=327.7 µs`) | `137,979 QPS` (POSIX 128 threads) | **`1.56×`** POSIX QPS, `0` allocs |
| **TCP Echo 1024B (64c) — Layer-1 `FiberIo`** | **`205,579 QPS`** (`p99=344.1 µs`) | `145,978 QPS` (`p99=1,441.8 µs`, POSIX) | **`4.2×`** lower p99 vs POSIX, `0` allocs |
| **TCP Echo 65536B (32c) — Layer-1 `FiberIo`** | **`65,044 QPS`** | `53,238 QPS` (`p99=2,752.5 µs`, POSIX) | **`1.22×`** POSIX QPS, `0` allocs |

### 1.7 Runnable Example: Graceful Stoppable TCP Server (`IoGroup` + `Closing*` + `next_scoped` + `recv_timeout`)

```mojo
from std.testing import assert_equal

from perno import (
    CoreShard,
    Duration,
    FiberExecutor,
    FiberIo,
    IoError,
    IoGroup,
    SockAddr,
    StopSource,
    StopToken,
    TcpListener,
    TcpStream,
)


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
                        var stream: TcpStream[FiberIo[].Fd]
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
                            var conn: TcpStream[FiberIo[].Fd],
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

### 3.1 `RetryPolicy`

`RetryPolicy` is a `TrivialRegisterPassable`, `Equatable`, `Writable` value type with NaN/Inf/overflow sanitization (`max_attempts` clamped `>= 1`, invalid multipliers clamped to `1.0`, backoff capped at `_MAX_BACKOFF_NS = 86_400 s`):

- `RetryPolicy.immediate(max_attempts)` — zero backoff delay.
- `RetryPolicy.fixed(max_attempts, backoff: Duration)` — constant delay between retries.
- `RetryPolicy.exponential(max_attempts, initial_backoff, backoff_multiplier=2.0, max_backoff=Duration.secs(60))` — capped exponential backoff (`initial_delay()`, `next_delay(current)`).

### 3.2 Complete Layer-0 Resilience Sender & `SenderAdaptor` Pipe Reference

| Sender / Builder (`from perno.resilience import ...`) | Pipe `SenderAdaptor` (`sender \| ...`) | Linear `BufLease`? | Key Mechanics |
| :--- | :--- | :---: | :--- |
| **`Retry[S, F]`** / `retry_sender(factory, policy)` | *(factory-driven)* | Yes | Trampoline `_in_drive` loop survives 200+ sync attempts without stack overflow; `TimingWheel` `SleepSender` backoff; stops immediately on `StopToken` / `STOPPED` |
| **`Fallback[S1, S2]`** / `fallback_sender(p^, s^)` | **`fallback_to(secondary^)`** (`FallbackStage`) | Yes | Separate `PinnedSlot`s for primary & secondary; never masks `set_stopped()` / `IoError.STOPPED` / active `StopToken` |
| **`Recover[S, E, V, F]`** / `recover_sender(s^, fn)` | **`recover_with(handler^)`** (`RecoverStage`) | Yes | Maps non-cancellation `S.Error -> S.Value`; never masks cancellation |
| **`Timeout[S]`** / `timeout_sender(s^, dur)` | **`timeout_after(dur)`** (`TimeoutStage`) | When `S: StopAwareSender` | Short-circuits pre-stopped outer token without starting `S`; `OptionalStopSlot` = `0 B` overhead for plain receivers; coexists cleanly with `perno.core.with_timeout` |
| **`AfterDelay[S]`** / `after_delay(s^, delay)` | **`delay_by(delay)`** (`AfterDelayStage`) | Yes | `SleepSender` prefix forwarding `StopToken`; skips starting `S` on early stop |
| **`Race[S1, S2]`** / `Race.hedged(...)` / `race_sender` / `hedged_race_sender` | **`race_with(s2^)`** / **`hedged_with(backup^, delay)`** (`RaceStage`) | `Deinitable` values | Immediate (`delay=0`) or hedged race: early primary win skips backup & cancels hedge timer; early primary failure launches backup immediately; cancels loser via `StopToken` & drains |
| **`HedgedSelect[S1, S2]`** / `hedged_select_sender` | *(delegates to `IoSelect`)* | `Deinitable` values | Heterogeneous hedged race built directly on `IoSelect[S1, AfterDelay[S2]]` returning `SelectValue[S1.Value, S2.Value]` |

### 3.3 Runnable Example: Zero-Alloc Layer-0 Resilience Pipeline on `CoreShard[SimProactor]`

```mojo
from std.testing import assert_equal, assert_true

from perno import (
    CoreShard,
    Duration,
    IoError,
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
| **`timeout`** | `(mut io, duration: Duration, op: def(mut I, StopToken) raises IoError -> V, stop_token = StopToken())` | Uses a **stack-pinned zero-alloc `_IoTimeoutGuard`** (offset-0 `IntrusiveOpHeader` + `TimerNode` + child `StopSource` + `outer_stop_node` chaining any outer `StopToken`)—zero heap allocations and zero extra fibers; distinguishes outer `IoError.STOPPED` from deadline `IoError.TIMED_OUT` |
| **`race`** & **`hedged_race`** | `(mut io, primary, backup, [hedge_delay], stop_token = StopToken())` | **Structured concurrency** over stack-pinned `_IoRaceShared[V]` + `_IoRaceBranchBox` + `WaitNode`s (`done1`, `done2`). Spawns branches via `io_spawn_raw`, cancels `hedge_stop` early if primary wins or fails, cancels losing branch via `branch_stop`, and **always joins** every spawned fiber via `io_await_wait_node` before stack-pinned boxes leave scope |
| **Sender Bridges** | `timeout_sender_io`, `race_senders`, `hedged_race_senders`, `hedged_select` | Awaits Layer-0 `Timeout`, `Race`, or `IoSelect[S1, AfterDelay[S2]]` directly inside any `Io` function with optional outer `StopToken` |

---

## 5. Deterministic Simulation Testing (`SimProactor`)

Perno brings TigerBeetle-style Deterministic Simulation Testing directly to Mojo async protocols via `SimProactor` (`perno/proactor/sim.mojo`)—**without writing mocks or duplicating protocol code**.

### 5.1 Write Once as `def proto[I: Io](mut io: I)`, Run Live AND Simulated

```mermaid
flowchart LR
  PROTO["Generic Protocol: def run_protocol[I: Io](mut io: I, ...)"]
  PROTO -->|"Monomorphize with FiberIo[DefaultProactor]"| LIVE["CoreShard() -> Kqueue / io_uring (0 extra insns!)"]
  PROTO -->|"Monomorphize with FiberIo[SimProactor]"| SIM["CoreShard[SimProactor](ProactorConfig(seed, sim_faults))"]
  SIM --> VNET["Virtual TCP + Virtual FS + Xoshiro256** Faults"]
  SIM --> VCLK["Virtual Clock Jump in poll_and_wait() (0 wall sleeps)"]
  SIM --> LEAK["verify_zero_leaks() (slabs + BufLease refcounts == 0)"]
```

- **Zero-cost production monomorphization**: Both `CoreShard` and `FiberExecutor` wire `SimProactor.virtual_now_ns` behind `@inline(.always)` `comptime if Self.P == SimProactor:`. Verified at `-O3` ARM64 ASM: **`DefaultProactor` emits `0` extra instructions (`10 vs 10` insns) and `0 ns` runtime overhead**.
- **Full virtual TCP & FS hooks**: `Io` provides `io_tcp_bind`, `io_tcp_connect`, and `io_file_open` which monomorphize to POSIX sockets/files on `DefaultProactor` and to `SimProactor`'s in-memory virtual port table, parked `accept`/`recv`/`recv_buffered` waiters, and virtual filesystem table when `Self.P == SimProactor`.

### 5.2 Fault Injection (`ProactorConfig` + `SimFaultConfig`)

`SimProactor` uses a deterministic `Xoshiro256StarStar` PRNG seeded via `ProactorConfig(seed=..., sim_faults=SimFaultConfig(...))`:

| `SimFaultConfig` Field | Default | `SimFaultConfig.chaos()` | Simulated Kernel Behavior |
| :--- | :---: | :---: | :--- |
| `short_io_pct` | `0` | `35` | Truncates `recv` / `send` / file reads & writes to partial byte counts |
| `reorder_pct` | `0` | `40` | Reorders completion delivery timestamps across in-flight operations |
| `enobufs_pct` | `0` | `15` | Injects `-ENOBUFS` on buffered receives |
| `delayed_notif_pct` | `0` | `75` | Delays `SEND_ZC` `IORING_CQE_F_NOTIF` notifications |
| `cancel_race_pct` | `0` | `30` | Races `submit_cancel` against in-flight completions (sometimes cancel wins with `-ECANCELED`, sometimes completion wins) |
| `buf_inc_pct` | `0` | `25` | Simulates `IOU_PBUF_RING_INC` incremental buffer consumption (`IORING_CQE_F_BUF_MORE`) |
| `min_delay_ns` / `max_delay_ns` | `1_000` / `50_000` | `500` / `100_000` | Virtual latency window sampled per operation |

### 5.3 Deterministic Virtual Clock Jumping & Leak Verification

When all fibers on a `SimProactor` shard are suspended waiting for I/O or timers, `SimProactor.poll_and_wait(timeout_ns, worker)` computes `earliest = min(deliver_at_ns)` across pending events and advances `virtual_now_ns` immediately to `min(earliest, virtual_now_ns + timeout_ns)` with **zero wall-clock sleeps**:

- **20 resilience DST seeds** (exercising exponential retry backoffs, 30s/10s/5s canceled timeouts, non-masking fallbacks, hedged races, and failover under `short_io_pct=40, reorder_pct=20`): complete in **`~0.3–0.8 ms` real wall time** (`tests/test_resilience.mojo`).
- **20 TCP + File protocol seeds × 5 simulated seconds** (`100` simulated seconds under `short_io_pct=60, reorder_pct=30`): complete in **`< 1 ms` real wall time** (`examples/dst_protocol_test.mojo`).
- **50 seeds × 5 simulated seconds** (`250` simulated seconds): complete in **`3.5 ms` real wall time** (`tests/test_dst_sim.mojo`).
- **Automated leak & timer assertions**:
  - `sim_shard.proactor_ref().verify_zero_leaks()` verifies `allocated_slabs == freed_slabs and active_lease_total() == 0`.
  - Checking `sim_shard.proactor_ref().virtual_now_ns < Duration.secs(2).as_ns()` proves that canceled `30s` / `10s` timers were genuinely removed from the `TimingWheel` rather than silently left behind.

### 5.4 Runnable Example: One Generic Resilient Protocol Tested Live & Across 20 DST Seeds

```mojo
from std.testing import assert_equal, assert_false, assert_true

from perno import (
    CalibratedClock,
    CoreShard,
    Duration,
    FiberExecutor,
    FiberIo,
    Io,
    IoError,
    IoGroup,
    ProactorConfig,
    SimFaultConfig,
    SimProactor,
    SockAddr,
    StopToken,
    TcpListener,
    TcpStream,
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
- [Compute Pipelines & SIMD](compute-pipelines-and-simd.md) — Heartbeat fork-join, single-entry `perno.pipeline` DAGs, `comptime_run`, Mermaid/DOT introspection, zero-cost `Tracing`, and register-fused `perno.simd`
- [Memory, Packaging & GPU](memory-packaging-and-gpu.md) — Hybrid `SlabAllocator[STATS]`, `TimingWheel`/`CalibratedClock`, cross-platform proactors, `.mojoc` packaging, and standalone `perno_gpu`
- [DESIGN.md](../DESIGN.md) — Full living architecture specification, ABI tables, and optimization history
