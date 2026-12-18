# Layer-0 P2300 Senders, Operator Algebra & Linear Safety

Perno's **Layer 0** (`perno.core`) is a zero-vtable, zero-heap-allocation implementation of the C++ P2300 `Sender` / `Receiver` / `OperationState` execution model built natively for Mojo 1.3. It pairs compile-time monomorphized state machines and a unified `|` / `&` / `group(...)` operator algebra with Mojo's linear `not Deinitable` types and origin tracking to prevent buffer use-after-free, forgotten I/O cancellations, and error-type mismatches at compile time.

> **When to use Layer 0 vs. Layer 1:** Reach for **Layer 0** when building ultra-low-latency custom I/O pipelines (such as pipelined HTTP/RESP parsers or zero-copy `BufLease` loops) where even a stackful fiber is unnecessary (`0.415 ns/op` static fused, `2.446 ns/op` dynamic `OpState`, `alloc_spy == 0`). For general network servers, RPC clients, and sequential `try`/`with` control flow, prefer **Layer 1 stackful fibers** (see [Fibers, Resilience & Deterministic Simulation Testing](fibers-resilience-and-dst.md)). For the three-tier API stability boundary (`perno` vs. `perno.spi` vs. `perno.experimental`), see [`docs/compatibility.md`](compatibility.md).

---

## 1. Zero-Vtable P2300 Architecture & Lifecycle

Every Layer-0 asynchronous workflow moves through three statically monomorphized phases with zero dynamic dispatch and zero heap allocations:

1. **Describe (`Sender`)**: A lightweight movable value declaring `comptime Value: Movable`, `comptime Error: Movable & Deinitable`, and an associated `comptime OpState[R: Receiver]: OperationState`.
2. **Pin in place (`connect`)**: `sender^.connect(receiver^, out op)` constructs `op: Self.OpState[R]` directly at its final memory address (`not Movable` in concrete implementations). Combinators nest child `OperationState`s inline inside `PinnedSlot[T]` using Mojo's `init_with` placement construction so an entire multi-stage pipeline lives in one contiguous stack or slab frame.
3. **Execute & Complete (`start` → `Receiver`)**: `op.start(worker)` submits work using an explicit register-passed `WorkerHandle` and completes by consuming the `Receiver` (`deinit self`) via exactly one of three terminal signals: `set_value(worker, val^)`, `set_error(worker, err^)`, or `set_stopped(worker)`.

```mermaid
flowchart LR
    S["Sender (Movable description)"] -->|"connect(deinit self, var receiver, out op)"| OP["OperationState (not Movable, pinned in-place)"]
    OP -->|"start(mut self, mut worker: WorkerHandle)"| EXEC["Proactor / TimingWheel / Trampoline"]
    EXEC -->|"Completion callback (IntrusiveOpHeader)"| R["Receiver (deinit self)"]
    R -->|"Success"| V["set_value(worker, var value: Value)"]
    R -->|"Failure"| E["set_error(worker, var err: Error)"]
    R -->|"Cancelled"| ST["set_stopped(worker)"]
```

### Core Trait Contracts (`perno/core/traits.mojo`)

| Trait / Type | Constraints & Key Members | Role |
| :--- | :--- | :--- |
| `Sender(Deinitable, Movable)` | `comptime Value: Movable`, `comptime Error: Movable & Deinitable`, `comptime OpState[R: Receiver]: OperationState`, `connect[R](deinit self, var receiver: R, out op: Self.OpState[R])` | Describes an async computation; supports linear `not Deinitable` `Value` types such as `BufLease`. |
| `Receiver(Deinitable, Movable)` | `set_value[T: Movable](deinit self, mut worker, var value: T)`, `set_error[E: Movable & Deinitable](deinit self, mut worker, var err: E)`, `set_stopped(deinit self, mut worker)` | Single-shot completion continuation (`deinit self` statically prevents double completion). |
| `OperationState(Deinitable)` | `start(mut self, mut worker: WorkerHandle)` (concrete impls add `not Movable`) | Pinned in-place state machine holding intrusive headers, timer nodes, and nested child `PinnedSlot`s. |
| `PinnedSlot[T: AnyType]` | `not Movable`, `Deinitable where is_trivially_deinitable[T]`, `unsafe_write(init_with=...)`, `unsafe_deinit()` / `unsafe_forget()` | Inline `!pop.array<1, T>` storage enabling in-place construction of `not Movable` child `OperationState`s while preventing silent leaks of non-trivial `T` at compile time. |
| `BufferRecycler` / `AsyncCancelSink` / `ProactorDrainer` / `IoBufferDomain` | `recycle_buf(...)`, `submit_cancel(...)`, `harvest_completions(...)`, `poll_and_wait(...)`, `IoBufferDomain.{HEAP, REGISTERED, SLAB, GPU_PINNED}` | Leaf traits and buffer-domain constants in Level 2 (`perno.core`, canonically exported via `perno.spi`) refined by Level 4 `Proactor`, Level 7 `Io`, and Level 8 `perno_gpu`, keeping the import DAG strictly acyclic. |
| `Send` / `Sync` + Whitelisted `Send*` (`perno/core/markers.mojo`) | `Send`, `Sync`, `SendInt`, `SendScalar[dt]`, `SendString`, `SendBytes`, `SendList[T: Send]`, `SendOptional[T: Send]`, `SendResult[V: Send, E: Send]`; `Duration`, `IoError`, `StopToken: Send & Sync`; `!Send !Sync` `LocalRc[T]` | Explicit cross-shard transfer markers (`SendInt` is `2 vs 2` insns vs `Int`, with no blanket `TrivialRegisterPassable` pointer-smuggling loophole; `fail_send_local_rc.mojo` enforces `!Send` on `LocalRc[T]`). |
| `Duration` / `Interval` / `IoError` / `IoErrorContext` | `Duration` (`8 B` `TrivialRegisterPassable`); `Interval` + native `enum MissedTickBehavior` (`BURST`/`DELAY`/`SKIP`); `IoError` (`4 B` hot-path errno + `NOTDIR`/`ISDIR`/`LOOP`, `is_transient`/`is_retryable`/`is_transient_accept_error`); cold `IoErrorContext` (`err.with_context(...)`); stack-pinned `TimeoutStopGuard` | Zero-cost time (`4 vs 4` insns vs `UInt64`), drift-free periodic timers (`Interval.tick()` `IntervalTickSender`), stack-pinned `TimingWheel` + outer `StopToken` chaining, and zero-bloat error context across macOS and Linux. |
| `LinearCancelable` / Conditional `Deinitable` | `Just[T]`, `Then`, `SelectValue`, `FallbackStage` propagate `not Deinitable` whenever holding linear `BufLease` | Prevents silent dropping of unconsumed linear `BufLease`s wrapped inside senders or combinator values at compile time (verified by **37/37** compile-fail fixtures including `Closing*`, `ClosingTempFile`, `!Send` `LocalRc`, and `BL-07` escape guards). |

---

## 2. 32-Byte `IntrusiveOpHeader`, Register-Passed `WorkerHandle` & Bounded Trampoline

### ABI-Locked 32-Byte `IntrusiveOpHeader` (`perno/core/header.mojo`)

Every asynchronous I/O request, timer callback, cross-shard wake, and fiber resume node embeds a pinned **32-byte** (`align_of == 8`, `not Movable`) `IntrusiveOpHeader` at offset 0 of its state struct.

| Byte Offset | Size (B) | Field | Type | Invariant / Purpose |
| :---: | :---: | :--- | :--- | :--- |
| `0` | `8` | `next` | `Optional[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]]` | Null-niche 8 B pointer **ABI-locked** to `VyukovMpscNode.next` (`size_of == 8, align_of == 8`). Enables zero-wrapper cross-thread MPSC enqueueing via `as_mpsc_node_ptr()` / `from_mpsc_node_ptr()`. |
| `8` | `8` | `complete_fn` | `CompleteFn` (`def(MutPointer[IntrusiveOpHeader, ...], mut WorkerHandle, Int32, UInt32) thin -> None`) | Non-nullable thin function pointer defaulting to `_noop_complete_fn` (avoids 16 B `Optional[fn]` bloat). |
| `16` | `4` | `res` | `Int32` | Completion result (bytes transferred `>= 0` or negative `IoError.code`). |
| `20` | `4` | `flags` | `UInt32` | CQE / completion flags (e.g., `IORING_CQE_F_MORE`, `IORING_CQE_F_NOTIF`, buffer IDs). |
| `24` | `1` | `op_kind` | `OpKind` (`enum`, 1 B) | 1-byte native `enum` discriminant (`NOP`, `ACCEPT`, `RECV`, `RECV_BUFFERED`, `SEND`, `SEND_ZC`, `CONNECT`, `READ_AT`, `WRITE_AT`, `FSYNC`, `TIMEOUT`, `CANCEL`, `TASK`, `CLOSE`, `RECV_FROM`, `SEND_TO`, `POLL`, plus FS/vectored variants). |
| `25` | `1` | `state` | `OpStateCode` (`enum`, 1 B) | 1-byte native `enum` discriminant (`INIT`, `SUBMITTED`, `CANCEL_PENDING`, `DONE`, `WAIT_NOTIF`, `DRAINING`). |
| `26` | `2` | `_pad` | `UInt16` | Explicit alignment padding. |
| `28` | `4` | `user_tag` | `UInt32` | Caller / backend metadata tag (e.g., proactor slot index or custom tag). |

Because `IntrusiveOpHeader` sits at offset 0 of every concrete `OperationState` (such as `SleepOp`, `RecvOp`, or `GpuPipelineOp`), completion callbacks recover the concrete state in one zero-cost bitcast (`op.unsafe_bitcast[Self]()`) with no vtable and no secondary heap allocation.

> **SROA Escape Invariant (`-O2` / `-O3`):** Concrete `OperationState.start()` methods escape the **whole** `self` via `Pointer(to=self)` rather than taking only `Pointer(to=self._header)`. Escaping the whole struct prevents LLVM's SROA pass from splitting fields past offset 32 and dead-store-eliminating state read back inside `_on_complete`.

### Zero-TLS `WorkerHandle` (`LD-5`, 64 B `TrivialRegisterPassable`)

Under **Locked Decision 5 (LD-5)**, core `perno/` never reads or writes ambient thread-local storage. Instead, every `start()`, `set_value()`, `set_error()`, `set_stopped()`, and `CompleteFn` receives `mut worker: WorkerHandle` explicitly in registers:

- **Shard identity & clock**: `shard_ptr` (opaque shard pointer), `now_ns_ptr: ImmPointer[UInt64, ImmUntrackedOrigin]` (cached shard monotonic clock), `shard_id: UInt16`.
- **Execution guards**: `inline_depth: UInt8`, `in_block_on: Bool` (rejects reentrant `block_on` nesting), `_is_standalone: Bool`, `_standalone_queue_addr: UInt`.
- **Zero-vtable thin callbacks**: `push_lifo_fn`, `push_fifo_fn`, `schedule_timer_fn`, `cancel_timer_fn`.

### Bounded Trampoline & Standalone Drain (`perno/core/trampoline.mojo`)

Inline completions (such as opportunistic non-blocking `kqueue` sends/recvs or synchronous `Just` chains) dispatch through `run_or_defer(worker, op, res, flags)`:

- **`worker.inline_depth < INLINE_DEPTH_LIMIT` (`16`)**: increments `inline_depth`, invokes `op[].complete(worker, res, flags)` directly on the current stack, and decrements `inline_depth` on return.
- **`worker.inline_depth >= 16` on a `CoreShard`**: writes `op[].res` / `op[].flags` and pushes `op` onto the shard's 1-slot LIFO `runnext` (`worker.push_lifo(op)`), unwinding stack frames before the reactor drains it via `dispatch_deferred(worker, op)`.
- **`worker.inline_depth >= 16` on `WorkerHandle.standalone()`**: calls `@inline(.never) _defer_standalone_drain(worker, op)`, which creates a single stack-resident `IntrusiveOpQueue`, records its address in `worker._standalone_queue_addr`, and drains arbitrarily deep chains iteratively with **0 heap allocations** and **0 fast-path instructions** (verified on 1,000-deep chains without stack overflow or dropped completions).

---

## 3. Unified `|` / `&` / `group(...)` Operator Algebra (`perno/core/algebra.mojo`)

Perno's Layer-0 senders share a zero-overhead algebraic composition surface modeled around three operators:

- **`|`** — Sequential pipe (`Then`, `LetValue`, or any extensible `SenderAdaptor` such as `with_timeout`, `with_stop_token`, or `perno.resilience` stages).
- **`&`** — Associatively flattened parallel fan-out (`WhenAllFlat[*Ss]`). Because `&` has higher precedence than `|` in Mojo, `a & b & c | then(merge)` requires no extra parentheses, and `((a & b) & c)`, `a & (b & c)`, and `(a & b) & (c & d)` all produce a single **flat** `Tuple`.
- **`group(...)`** — Opaque `GroupSender` wrapper opting into nested tuple output (`group(a & b) & c` produces `Tuple[Tuple[A, B], C]`) with **0 bytes** of `OperationState` overhead (`OpState[R] == S.OpState[R]`).

### Algebra Primitive Reference

| Primitive | Module / Prelude | Result `Value` / Behavior | OpState Overhead |
| :--- | :--- | :--- | :---: |
| `ComposableSender(Sender)` | `perno.spi` / `perno.core.algebra` | Mixin trait adding `\|`, flattened `&`, and `.grouped()` to any `Sender`. Implemented by all core senders (`Just`, `JustError`, `SleepSender`, `Then`, `LetValue`, `WhenAll`, `WhenAllFlat`, `IoSelect`, `WithTimeout`, `WithStopToken`, `GroupSender`, `PipeSender`). | `0 B` |
| `SenderAdaptor` | `perno.spi` / `perno.core.algebra` | Extensible RHS pipe-stage protocol (`comptime OutSender[S: Sender]: Sender` + `apply(deinit self, var sender: S)`). | `0 B` |
| `pipe(s)` / `PipeSender[S]` | `perno.spi` / `perno.core.algebra` | Lifts any plain external `Sender` (not conforming to `ComposableSender`) onto the LHS of `\|` or `&`. | `0 B` |
| `then(f)` / `ThenStage` | `perno.spi` / `perno.core.algebra` | Maps `S.Value -> VOut` synchronously (supports thin functions, `{imm}` closures, void returns, and linear `BufLease`). | `0 B` over `Then` |
| `let_value(f)` / `LetValueStage` | `perno.spi` / `perno.core.algebra` | Monadic `S.Value -> SOut` chaining into a second pinned `OperationState` (supports `not Movable` child ops and linear `BufLease`). | `0 B` over `LetValue` |
| `a & b` / `when_all(a, b, ...)` / `WhenAllFlat[*Ss]` | `perno.spi` / `perno.core.algebra` | Variadic (`N >= 2`) associatively flattened fan-out producing flat `Tuple[S0.Value, S1.Value, ...]`. Enforces `_AllSameError`, forwards parent `StopToken`, and cancels siblings on first error/stop. | Inline `Tuple[*OpSlots]` |
| `group(s)` / `s.grouped()` / `GroupSender[S]` | `perno.spi` / `perno.core.algebra` | Stops `&` from flattening an inner `WhenAllFlat`, preserving nested `Tuple` structure (fluent `.grouped()` mirrors `ComposableStage.grouped()`). | `0 B` |
| `PinnedSlot.connect_sender(s^, r^)` | `perno.spi` / `perno.core.traits` | Connects a `Sender` + `Receiver` directly into a stack-pinned `PinnedSlot[S.OpState[R]]` in-place with zero copies or moves. | `0 B` |
| `with_timeout(dur)` / `WithTimeoutStage` | `perno.spi` / `perno.core.algebra` | Wraps `S` (`S.Error == IoError`) in a `TimingWheel` deadline (`IoError.TIMED_OUT` on expiry; cancels inner op via `StopToken` and drains before completing). | `0 B` over `WithTimeout` |
| `with_stop_token(tok)` / `WithStopTokenStage` | `perno.spi` / `perno.core.algebra` | Injects a `StopToken` (`StopTokenProvider`) into any stop-aware sender or pipeline with zero heap allocations. | `0 B` over `WithStopToken` |

### Runnable Example: `|`, Associative Flat `&`, `group(...)`, `when_all`, `with_timeout` & `with_stop_token`

```mojo
from perno import Duration, StopSource
from perno.spi import (
    CoreShard,
    Just,
    SimProactor,
    SleepSender,
    group,
    let_value,
    then,
    when_all,
    with_stop_token,
    with_timeout,
)


def add_one(var x: Int) -> Int:
    return x + 1


def double_sender(var x: Int) -> Just[Int]:
    return Just[Int](x * 2)


def sum3(var t: Tuple[Int, Int, Int]) -> Int:
    return t[0] + t[1] + t[2]


def sum_grouped(var t: Tuple[Tuple[Int, Int], Int]) -> Int:
    return t[0][0] + t[0][1] + t[1]


def main() raises:
    var shard = CoreShard[SimProactor]()
    var stop_src = StopSource()

    # 1. Associatively flattened `&` (all 3 groupings produce flat Tuple[Int, Int, Int]):
    #    `&` binds tighter than `|`, so no outer parentheses are needed around the fan-out.
    var flat_res = shard.block_on(
        Just[Int](10) & Just[Int](20) & Just[Int](12)
        | then(sum3)
        | then(add_one)
        | let_value(double_sender)
        | with_timeout(Duration.ms(50))
        | with_stop_token(stop_src.token())
    )
    print(
        "flat_res =", flat_res, "stopped =", stop_src.stop_requested()
    )  # 86, False

    # 2. Equivalent variadic `when_all(...)` produces the same flat 3-tuple:
    var wa_res = shard.block_on(
        when_all(Just[Int](100), Just[Int](20), Just[Int](3)) | then(sum3)
    )
    print("wa_res =", wa_res)  # 123

    # 3. Explicit `group(...)` opts into nested Tuple[Tuple[Int, Int], Int]:
    var grouped_res = shard.block_on(
        group(Just[Int](10) & Just[Int](20)) & Just[Int](12) | then(sum_grouped)
    )
    print("grouped_res =", grouped_res)  # 42

    # 4. Timeout over a flat fan-out of SleepSenders cancels all branches cleanly on virtual time:
    try:
        _ = shard.block_on(
            SleepSender(Duration.secs(10)) & SleepSender(Duration.secs(10))
            | with_timeout(Duration.ms(5))
        )
    except err:
        print("fanout timeout:", err)  # IoError(ETIMEDOUT)
```

### Extending Layer 0 with Option B Senders & Custom `SenderAdaptor`s

Because `ComposableSender` and `SenderAdaptor` live in Level 2 (`perno.core`), higher-level opt-in Option B submodules such as `perno.resilience` (Level 7b) plug directly into `|` and `&` with zero circular imports and zero runtime cost when unused:

- **Option B & Option A Senders**: `perno.resilience` (`Retry`, `Fallback`, `Recover`, `Timeout`, `AfterDelay`, `Race`, `CircuitBreakerSender`), `perno.sync` async-primitive senders (`AsyncSemaphore`, `AsyncMutex`, `Notify`, `Watch`, `BoundedChannel` + `Local*`), `perno.core.timer` (`IntervalTickSender`), `perno.sched` (`SpawnBlocking*Sender`, `AsyncCompute*Sender`), `perno.io` (`RecvFromSender`, `SendToSender`, `SendTimeoutSender`, `File*Sender`), and standalone `perno_compute.pipeline` (`ComputeStageSender` / `pipeline_sender`, `TryComputeStageSender` / `try_pipeline_sender`) + `perno_gpu.GpuPipelineSender` all conform to `ComposableSender`, so they participate directly on both sides of `|` and `&`.
- **Pipe Adaptors**: `perno.resilience` (`fallback_to`, `recover_with`, `timeout_after`, `delay_by`, `race_with`, `hedged_with`, `with_circuit_breaker`) and standalone `perno_compute.pipeline` (`on_compute(stage^, shard)`) conform to `SenderAdaptor`, so they sit cleanly on the RHS of `sender | adaptor`.
- **Plain `Sender`s** that only implement `Sender` (not `ComposableSender`) still compose on the RHS of `&` directly, or on the LHS of `|`/`&` via zero-overhead `pipe(sender^)`.

```mojo
from std.builtin.rebind import downcast, rebind_var
from std.memory import Pointer

from perno import Duration, IoError, StopToken
from perno.spi import (
    ComposableSender,
    CoreShard,
    Just,
    JustError,
    Receiver,
    Sender,
    SenderAdaptor,
    SimProactor,
    StopTokenProvider,
    WorkerHandle,
    then,
)
from perno.resilience import fallback_to, recover_with, timeout_after


# Custom SenderAdaptor multiplying an Int sender's output by a factor (0 B extra state)
struct ScaleRecv[R: Receiver](Deinitable, Receiver, StopTokenProvider):
    var _r: Self.R
    var _factor: Int

    def __init__(out self, var r: Self.R, factor: Int):
        self._r = r^
        self._factor = factor

    def set_value[T: Movable](deinit self, mut worker: WorkerHandle, var value: T):
        comptime assert T == Int
        self._r^.set_value(worker, rebind_var[Int](value^) * self._factor)

    def set_error[E: Movable & Deinitable](deinit self, mut worker: WorkerHandle, var err: E):
        self._r^.set_error(worker, err^)

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self._r^.set_stopped(worker)

    def get_stop_token(self) -> StopToken:
        comptime if conforms_to(Self.R, StopTokenProvider):
            return (
                Pointer(to=self._r)
                .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                .get_stop_token()
            )
        return StopToken()


struct ScaleSender[S: Sender](
    ComposableSender,
    Deinitable where conforms_to(S, Deinitable),
):
    comptime Value = Int
    comptime Error = Self.S.Error
    comptime OpState[R: Receiver] = Self.S.OpState[ScaleRecv[R]]

    var _sender: Self.S
    var _factor: Int

    def __init__(out self, var sender: Self.S, factor: Int):
        comptime assert Self.S.Value == Int
        self._sender = sender^
        self._factor = factor

    def connect[R: Receiver](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = self._sender^.connect(ScaleRecv[R](receiver^, self._factor))


struct ScaleAdaptor(SenderAdaptor):
    comptime OutSender[S: Sender] = ScaleSender[S]
    var _factor: Int

    def __init__(out self, factor: Int):
        self._factor = factor

    def apply[S: Sender](deinit self, var sender: S) -> Self.OutSender[S]:
        return ScaleSender[S](sender^, self._factor)


def on_err(err: IoError) -> Int:
    return -1


def main() raises:
    var shard = CoreShard[SimProactor]()

    # Mix custom SenderAdaptor + Option B perno.resilience adaptors on one `|` pipeline:
    var v = shard.block_on(
        JustError[IoError, Int](IoError.CONNREFUSED)
        | fallback_to(Just[Int](21))
        | ScaleAdaptor(2)
        | timeout_after(Duration.ms(10))
        | recover_with(on_err)
    )
    print("resilient scaled value =", v)  # 42
```

---

## 4. Linear `not Deinitable` Safety (`perno/core/linear.mojo`)

In asynchronous I/O runtimes (`io_uring`, `kqueue`), the two nastiest memory-safety bugs are:
1. **Stack/buffer use-after-free while the kernel holds a DMA pointer** (e.g., an error raises out of a function while an async read or zero-copy `SEND_ZC` is still in flight).
2. **Leaked or use-after-release kernel buffer-ring leases** (e.g., forgetting to recycle a `BufLease` or reading a `Span` after recycling its buffer back to the ring).

Perno eliminates both classes at **compile time** using Mojo 1.3's linear (`not Deinitable`) types and origin tracking, with custom compiler diagnostics pointing directly to the fix idiom.

### Linear Buffer & In-Flight Token Family

| Type | Traits & Size | Purpose & Consumption Contract |
| :--- | :--- | :--- |
| `BufLease` | `Movable, not Deinitable` (`32 B`) | Zero-copy slice leased from a kernel/sim buffer ring (`bgid`, `bid`, `ptr`, `len`, `flags`). `as_span(ref self) -> Span[UInt8, origin_of(self)]` ties the view's origin to `self`, making use-after-release a compile-time error at 0 B / 0 ns cost. Must be consumed via `lease^.release(proactor)`, `stream.send_lease(io, lease^)`, or `with lease^.scope(proactor) as data:`. |
| `BufLeaseScope[P]` | `Movable, not Deinitable` (`40 B`) | Owning linear `with`-block guard tracking `proactor_origin` (`__accesses(none Self.proactor_origin)`). Releases the lease automatically on normal exit **and** on every `raise` exit (`raises IoError`, `raises Error`, etc.). |
| `InFlightOp[buf_origin, P]` | `not Movable, not Deinitable` (`64 B`) | Pinned linear token borrowing caller buffer `buf_origin`. Must be consumed via `op^.await_complete(proactor, worker)` or `op^.cancel_and_drain(proactor, worker)` on every path (including `raise`), guaranteeing the borrowed buffer outlives kernel DMA. |
| `ScopedInFlightOp[P]` (`InFlightScope`) | `not Movable, not Deinitable` (`80 B`) | Owning linear `with`-block guard constructed in place via `InFlightOp.scope(buf_ptr, buf_len, fd, proactor, worker, op_kind)`. Tracks `proactor_origin`, `worker_origin`, and `buf_origin` with `__accesses(none ...)` and invokes `cancel_and_drain` in `def __exit__(deinit self)` on all normal and raising exits. |
| `OwnedInFlightOp[P]` | `not Movable, not Deinitable` (`32 B`) | Slab-backed linear token whose `IntrusiveOpHeader` and buffer live in a `SlabAllocator` block rather than on the stack. Supports O(1) non-blocking cancellation via `op^.cancel_to_quarantine(proactor, quarantine, cleanup_fn, ctx)`, moving only the 8 B slab pointer into `CancelQuarantine` without ever relocating `IntrusiveOpHeader`. |

### Dynamic `SEND_ZC` `CQE_F_NOTIF`, Multishot `CQE_F_MORE` & Pre-Submit Unwind Safety

In Linux `io_uring`, `IORING_OP_SEND_ZC` produces **two** CQEs: a primary completion carrying the transferred byte count (`res`) with `IORING_CQE_F_MORE` set (meaning the NIC still references user memory), followed later by a notification CQE carrying `IORING_CQE_F_NOTIF` releasing the buffer. Similarly, multishot `ACCEPT` / `RECV_BUFFERED` SQEs keep `op_ptr` live until a terminating CQE arrives without `IORING_CQE_F_MORE`.

`InFlightOp` and `OwnedInFlightOp` enforce this full state machine inside `_inflight_complete_cb`, `is_done()`, `_pump_until_done()`, and `CancelQuarantine.reap()`:

```mermaid
stateDiagram-v2
    [*] --> INIT: InFlightOp / OwnedInFlightOp init
    INIT --> DONE: cancel_and_drain before submit (returns None, 0 spurious cancels)
    INIT --> SUBMITTED: proactor.submit_*()
    SUBMITTED --> WAIT_NOTIF: SEND_ZC CQE with IORING_CQE_F_MORE (preserves primary res)
    SUBMITTED --> SUBMITTED: Multishot CQE with IORING_CQE_F_MORE
    SUBMITTED --> CANCEL_PENDING: cancel_and_drain / cancel_to_quarantine -> submit_cancel()
    CANCEL_PENDING --> CANCEL_PENDING: In-flight multishot CQE with IORING_CQE_F_MORE
    WAIT_NOTIF --> DONE: CQE with IORING_CQE_F_NOTIF (buffer released)
    SUBMITTED --> DONE: Final CQE (CQE_F_MORE == 0)
    CANCEL_PENDING --> DONE: Terminating CQE (CQE_F_MORE == 0)
    DONE --> [*]
```

Key guarantees:
- **Pre-submit unwind safety**: Both `InFlightOp` and `OwnedInFlightOp` start at `OpStateCode.INIT`. If code unwinds after taking `header_ptr()` but before `submit_*()`, `cancel_and_drain` returns `None` immediately (and `cancel_to_quarantine` invokes `cleanup_fn` immediately) with **zero** spurious `ASYNC_CANCEL` SQEs and **zero** hangs.
- **No premature buffer release**: `_pump_until_done`, `is_done()`, and `CancelQuarantine.reap()` all require `state == OpStateCode.DONE and (flags & IORING_CQE_F_MORE) == 0` before returning or reaping the slab block.

### Linear `BufLease` Through Combinators & `_AllValuesDeinitable` Leak Rejection

Single-path combinators (`Just`, `Then`, `LetValue`, `WithStopToken`, `PipeSender`, `GroupSender`) and `WhenAllFlat` support linear `not Deinitable` `BufLease` values directly. However, **canceling a multi-branch `WhenAllFlat` mid-flight** via an outer `WithTimeout` creates a subtle hazard: if branch 0 has already produced a linear `BufLease` and stored it inside `_WhenAllFlatShared._vals[0]` while branch 1 is still pending, an outer timeout firing would force `WhenAllFlatOp` to discard branch 0's stored `BufLease` without a `BufferRecycler`, silently leaking a kernel ring buffer!

Perno closes this loophole **at compile time** via `_AllValuesDeinitable[Ss]` in `perno/core/combinators.mojo`:

<!-- doc-test: fragment -->
```mojo
comptime _SenderValIsDeinitable[S: Sender] = conforms_to(S.Value, Deinitable)
comptime _AllValuesDeinitable[Ss: TypeList[Trait=Sender, _]] = Ss.all[
    _SenderValIsDeinitable
]()

struct WhenAllFlat[*Ss: Sender](
    ComposableSender,
    StopAwareSender where (
        Ss.all_conforms_to[StopAwareSender]() and _AllValuesDeinitable[Ss]
    ),
    _IsWhenAllFlat,
): ...
```

Because `WithTimeout[S]` enforces:
<!-- doc-test: fragment -->
```mojo
comptime assert conforms_to(Self.S.Value, Deinitable) or conforms_to(
    Self.S, StopAwareSender
), "WithTimeout requires S.Value to be Deinitable or S to conform to StopAwareSender"
```
a multi-branch `WhenAllFlat` containing any non-`Deinitable` `BufLease` branch **does not** conform to `StopAwareSender` and its `Tuple` value is **not** `Deinitable`, so `(lease_sender_a & lease_sender_b) | with_timeout(...)` is **rejected at compile time**.

- **Safe single-branch pattern**: `recv_buf_sender | with_timeout(Duration.ms(10))` compiles because a single `StopAwareSender` (like `RecvBufferedSender`) cancels in-flight work and recycles any late buffer itself.
- **Safe multi-branch pattern**: Attach `with_timeout(...)` and consume/recycle each branch's `BufLease` into a `Deinitable` value (such as `Int` or parsed struct) **before** joining with `&`:

```mojo
from std.collections import Array
from std.memory import Pointer

from perno.spi import (
    BufLease,
    BufferRecycler,
    CoreShard,
    Just,
    SimProactor,
    StopAwareSender,
    then,
)


struct DemoRecycler(BufferRecycler, Defaultable):
    var recycled: Int

    def __init__(out self):
        self.recycled = 0

    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        self.recycled += 1


def main() raises:
    var shard = CoreShard[SimProactor]()
    var backing: Array[UInt8, 4] = [0x41, 0x42, 0x43, 0x44]
    var raw = Pointer(to=backing[0]).unsafe_origin_cast[MutUntrackedOrigin]()
    var rec = DemoRecycler()
    var rec_ptr = Pointer(to=rec).unsafe_origin_cast[MutUntrackedOrigin]()

    # 1. Origin-tracked BufLeaseScope: `data` cannot outlive the `with` block
    var l0 = BufLease(UInt16(0), UInt16(1), raw, 4, UInt32(0))
    with l0^.scope(rec) as data:
        print("first_byte =", data[0])  # 65; Span[UInt8, origin_of(scope)] — 0 B / 0 ns
    print("recycled after scope =", rec.recycled)  # 1

    # 2. Safe multi-branch pattern: consume each branch's BufLease into Deinitable Int before `&`
    def _consume_lease(var lease: BufLease) {imm rec_ptr} -> Int:
        var n = lease.len
        lease^.release(rec_ptr[])
        return n

    var l1 = BufLease(UInt16(0), UInt16(2), raw, 32, UInt32(0))
    var l2 = BufLease(UInt16(0), UInt16(3), raw, 64, UInt32(0))

    def _sum2(var t: Tuple[Int, Int]) -> Int:
        return t[0] + t[1]

    var total = shard.block_on(
        (Just(l1^) | then(_consume_lease))
        & (Just(l2^) | then(_consume_lease))
        | then(_sum2)
    )
    print("total bytes =", total, "recycled =", rec.recycled)  # 96, 3
    _ = backing[0]
```

### Compile-Fail Safety Guarantee Table

All **37/37** compile-fail fixtures in `tests/compile_fail/` are CI-verified via `pixi run test-compile-fail`, alongside `_AllValuesDeinitable` comptime assertions in `tests/test_core_algebra.mojo` and **8** `doc-test: compile-fail` snippets in `docs/troubleshooting.md`:

| Violation Prevented | Fixture / Mechanism | Exact Compiler Diagnostic Substrings |
| :--- | :--- | :--- |
| Dropping unconsumed `InFlightOp` | `fail_drop_inflight.mojo` | `abandoned without being explicitly destroyed` / `InFlightOp must be consumed` |
| Raising an error over an unconsumed `InFlightOp` | `fail_raise_over_inflight.mojo` | `abandoned without being explicitly destroyed` / `value was not consumed when an error is thrown` |
| Dropping unconsumed `OwnedInFlightOp` | `fail_drop_owned_inflight.mojo` | `abandoned without being explicitly destroyed` / `OwnedInFlightOp must be consumed` |
| Dropping unconsumed `BufLease` | `fail_drop_buf_lease.mojo` | `abandoned without being explicitly destroyed` / `BufLease must be returned via release` |
| Use-after-release of `BufLease.as_span()` | `fail_buf_lease_uaf.mojo` | `uninitialized value` (`lease`) |
| Dropping `BufLeaseScope` outside `with` | `fail_drop_buf_lease_scope.mojo` | ``BufLeaseScope must be consumed via a `with` statement`` |
| Dropping `ScopedInFlightOp` outside `with` | `fail_drop_scoped_inflight.mojo` | ``ScopedInFlightOp must be consumed via a `with` statement`` |
| Dropping linear `Closing*` guards outside `with` (8 fixtures) | `fail_drop_closing_{file,listener,pipe,stream,temp_file,udp_socket,unix_listener,unix_stream}.mojo` | `abandoned without being explicitly destroyed` / linear `Closing*` (`ClosingTempFile`) must be consumed via `with` / `cleanup()` / `persist()` / `into_parts()` |
| Raising an error over an unconsumed `Closing*` guard (4 fixtures) | `fail_raise_over_closing_{file,stream,temp_file,udp_socket}.mojo` | `abandoned without being explicitly destroyed` / `value was not consumed when an error is thrown` |
| Escaping `FiberExecutor` / `ProactorIo` past borrowed `CoreShard` / `Proactor` (`BL-07`, 4 fixtures) | `fail_escape_proactor_{fiber_executor,fiber_executor_sim,io,io_shard}.mojo` | `origin` / cannot outlive borrowed `CoreShard` or `Proactor` |
| Dropping `Just[BufLease]` unconsumed | `fail_drop_just_buf_lease.mojo` | `abandoned without being explicitly destroyed` / `Just[T] holding a linear non-Deinitable value` |
| Dropping `Then(Just[BufLease], ...)` unconsumed | `fail_drop_then_just_buf_lease.mojo` | `abandoned without being explicitly destroyed` / `Then` |
| Dropping `SelectValue` holding linear `BufLease` | `fail_drop_select_value_buf_lease.mojo` | `abandoned without being explicitly destroyed` / `SelectValue holding a linear non-Deinitable value` |
| Dropping `FallbackStage` holding linear `BufLease` | `fail_drop_fallback_stage_buf_lease.mojo` | `abandoned without being explicitly destroyed` / `FallbackStage holding a linear non-Deinitable secondary sender` |
| Moving a pinned `OperationState` | `fail_move_opstate.mojo` | `Movable` / `cannot transfer value` |
| Transferring a `!Send` value across shards | `fail_send_nonsend.mojo` | `does not conform to trait 'Send'` |
| Sending a `!Send` `LocalOneshotSender` across shards | `fail_send_local_oneshot.mojo` | `Send` / `does not conform to trait 'Send'` |
| Sending a `!Send` `LocalRc[T]` across shards | `fail_send_local_rc.mojo` | `Send` / `does not conform to trait 'Send'` |
| Wrapping a `!Send` type in `SendOptional[T]` | `fail_send_optional_nonsend.mojo` | `SendOptional` / `has 'Send' type` |
| Mismatched `Error` types in `WhenAll` | `fail_when_all_error_mismatch.mojo` | `constraint failed` / `WhenAll requires S1.Error == S2.Error` |
| Non-`IoError` sender in `WithTimeout` | `fail_with_timeout_error_mismatch.mojo` | `constraint failed` / `WithTimeout requires S.Error == IoError` |
| Mismatched `Error` types in `IoSelect` | `fail_io_select_error_mismatch.mojo` | `constraint failed` / `IoSelect requires S1.Error == S2.Error` |
| Mismatched `Error` types in `LetValue` | `fail_let_value_error_mismatch.mojo` | `constraint failed` / `LetValue requires S.Error == SOut.Error` |
| Passing immutable `Span` into `recv` | `fail_immut_span_recv.mojo` | `no matching method in call to 'recv'` (`Span[UInt8, ImmStaticOrigin]`) |
| `WithTimeout` over multi-branch linear `WhenAllFlat` | `_AllValuesDeinitable[Ss]` (`test_core_algebra.mojo`) | `not conforms_to(WhenAllFlat, StopAwareSender)` → `WithTimeout requires S.Value to be Deinitable or S to conform to StopAwareSender` |

---

## 5. Zero-Cost Cooperative Cancellation & Performance

### Intrusive Cancellation & `OptionalStopSlot` (`perno/core/stop.mojo`)

Cooperative cancellation uses zero heap allocations by embedding intrusive nodes directly inside `OperationState`s:

- **`StopSource`** (`16 B`, `not Movable`): owns an inline `StopState` (`_stopped: Atomic[UInt8]`, `_lock: Atomic[UInt8]`, `_head: Optional[MutPointer[StopCallbackNode, ...]]`).
- **`StopToken`** (`8 B`, `Copyable`): lightweight pointer handle produced by `src.token()`, exposing `stop_possible()`, `stop_requested()`, `register_callback(node, worker)`, and `unregister_callback(node)`.
- **`StopCallbackNode`** (`40 B`, `not Movable`): intrusive doubly-linked node embedded in stop-aware `OperationState`s. `StopState.request_stop(worker)` transfers the list head under lock, unlocks before invoking each callback (preventing deadlock if a callback unregisters), and cancels in-flight timers or submits `proactor.submit_cancel`.
- **`OptionalStopSlot[enabled: Bool]`**: compile-time specialization parameterized by `conforms_to(Self.R, StopTokenProvider)`. When `enabled == False`, it stores two zero-byte `_EmptyStopStorage` fields and compiles away every stop check/register/unregister to **0 bytes and 0 instructions**. When `enabled == True`, it stores `StopCallbackNode` (`40 B`) + `StopToken` (`8 B`) = `48 B`.

### Compiler-Verified `OperationState` & Core Type Sizes (Mojo 1.3, 64-bit)

| Type | Size (B) | Align (B) | Notes |
| :--- | :---: | :---: | :--- |
| `IntrusiveOpHeader` | `32` | `8` | Offset 0 = `VyukovMpscNode.next`; non-nullable `CompleteFn` |
| `TimerNode` | `40` | `8` | Intrusive doubly-linked `TimingWheel` node |
| `WorkerHandle` | `64` | `8` | `TrivialRegisterPassable`, zero ambient TLS (`LD-5`) |
| `Duration` / `IoError` / `MissedTickBehavior` | `8` / `4` / `1` | `8` / `4` / `1` | Identical ABI to `UInt64` / `Int32` / 1 B native `enum` (`IoErrorContext` is cold-path only) |
| `StopSource` / `StopToken` / `StopCallbackNode` | `16` / `8` / `40` | `8` | Zero-heap intrusive cancellation primitives |
| `OptionalStopSlot[False]` / `OptionalStopSlot[True]` | **`0`** / `48` | `1` / `8` | Completely erased for non-`StopTokenProvider` receivers |
| `Just[Int]` / `JustOp[Int, _EmptyRecv]` | **`8`** / **`16`** | `8` | Minimal immediate value sender (`-8 B` in Wave 1; linear when `T` is linear) & state |
| `ThenOp` (`Just[Int] \| then(...)`, `_EmptyRecv`) | **`16`** | `8` | Exact zero-byte fusion over `JustOp` |
| `LetValueOp` (`Just[Int] \| let_value(...)`, `_EmptyRecv`) | **`48`** | `8` | Two inline `PinnedSlot`s; full 2-stage pinned `LetValue+Then` pipeline `<= 128 B` |
| `OneshotOpState` | `-32 B` vs inline hdr | `8` | Reuses refcounted `OneshotSlot.wake_hdr` (UAF-safe across teardown) |
| `SleepOp[_EmptyRecv]` *(non-stop)* | **`88`** | `8` | `OptionalStopSlot[False]` = `0 B` (`<= 96 B` budget) |
| `SleepOp[_StopRecv]` *(stop-aware)* / `WithStopTokenOp[SleepSender, _EmptyRecv]` | `144` | `8` | Adds `48 B` `OptionalStopSlot[True]` + `8 B` `StopToken` receiver |
| `WithTimeoutOp[SleepSender, _EmptyRecv]` | `272` | `8` | Embeds inner `SleepOp`, `TimerNode`, `_TimeoutTimerBox`, `StopSource` |
| `SelectValue[Int, Int]` | **`16`** | `8` | Mojo 1.3 `union` (`24 B -> 16 B` for `Int`, `136 B -> 72 B` for 64 B payloads, `-47%`) |
| `BufLease` / `BufLeaseScope[P]` | `32` / `40` | `8` | Linear `not Deinitable` buffer lease & owning `with` guard |
| `InFlightOp[P]` / `ScopedInFlightOp[P]` / `OwnedInFlightOp[P]` | `64` / `80` / `32` | `8` | Linear `not Deinitable` stack-pinned & slab-backed I/O tokens |

### Verified `-O3` ARM64 ASM Parity & Benchmark Results (Apple M1, Mojo `1.3.0 (421b1046)`)

All measurements below are raw wall-clock 3-run medians (`0` loop-overhead subtraction) verified sequentially on an idle Apple Silicon M1 (`arm64-apple-darwin27.2.0`, 2026-12-18) with **Mojo `1.3.0 (421b1046)`** at `-O3` and `PERNO_REQUIRE_ALLOC_SPY=1 DYLD_INSERT_LIBRARIES=/tmp/libperno_alloc_spy.dylib` confirming **`alloc_spy == 0`**:

- **`|` / `&` Zero-Overhead ASM Parity**:
  - `Just(x) | then(_add1) | let_value(...)` compiles to **byte-identical ARM64 `-O3` ASM (3 instructions)** compared to nested `LetValue(Then(...), ...)`.
  - `Just(a) & Just(b) & Just(c) | then(_sum3)` constant-folds to **3 instructions** (`add`, `add`, `ret`).
  - `GroupSender` and `PipeSender` satisfy `comptime assert size_of[OpState]() == size_of[Inner.OpState]()` (`0 B` overhead).
- **Microbenchmarks (`pixi run bench-micro`)**:
  - Static fused L0 `OpState` (`Just | Then`): **`0.414 ns/op`** (`0.400 ns` best, `alloc_spy == 0`).
  - Dynamic L0 `OpState` (`LetValue + Pin + 2×HdrCB`, `128 B` state): **`2.359 ns/op`** (`2.348 ns` best; beating the `< 3.0 ns` L0 budget, `alloc_spy == 0`).
  - `CoreShard` local LIFO push+pop+run: **`2.088 ns/op`** (`2.076 ns` best; `alloc_spy == 0`).
- **Pure Layer-0 Pipelined Loopback (`pixi run bench-l0`, zero fibers, `write_arms == 0`, `alloc_spy == 0`)**:
  - TCP 2T `127.0.0.1` HTTP/1.1 (`P=16`, 1c): **`783,721 req/s`** median / **`914,186 req/s`** peak (`20.46 µs` med / `16.62 µs` best batch p50, `1.04 µs` best amort).
  - TCP 2T `127.0.0.1` RESP (`P=16`, 1c): **`870,908 req/s`** median / **`1,074,926 req/s`** peak (`18.29 µs` med / `13.62 µs` best batch p50, `0.85 µs` best amort).
  - `AF_UNIX` 1T HTTP/1.1 / RESP (`P=1`): **`451,673 req/s`** (`458.2k` peak, `p50 = 2.17–2.21 µs`) / **`471,896 req/s`** (`481.6k` peak, `p50 = 2.08–2.12 µs`).
- **Multi-Connection Macrobenchmarks (`pixi run bench-macro`, `alloc_spy == 0`)**:
  - TCP 2T HTTP/1.1 `P=16` (32c): **`1,950,819 QPS`** med / **`3,231,388 QPS`** peak (`write_arms == 0`), **`168 B/conn`** idle connection footprint (`128 B` `FdSlot`).
  - TCP Echo 64 B / 1024 B (64c) Layer-0 `Kqueue`: **`221,106 QPS`** (`242.2k` peak) / **`276,642 QPS`** (`297.7k` peak, `alloc_spy == 0`).

---

## Behavioral Notes & Further Reading

- **`WhenAll` vs. `WhenAllFlat`**: Legacy binary `WhenAll(s1^, s2^)` requires `Deinitable` branch values and produces nested `Tuple[S1.Value, S2.Value]`; prefer `&` / `when_all(...)` (`WhenAllFlat`), which flattens associatively, supports linear `BufLease` values, and gates `StopAwareSender` on `_AllValuesDeinitable[Ss]`.
- **Single-Error Enforcement**: `WhenAll`, `WhenAllFlat`, `IoSelect`, `LetValue`, `ThenReceiver`, and `WithTimeout` enforce compile-time `Error` equality (`comptime assert`) rather than bitcasting incompatible error slots.
- **No Reentrant `block_on`**: Calling `shard.block_on(...)` while `worker.in_block_on` is already `True` is rejected to prevent reactor self-deadlock.
- **`StopSource` Lifetime Under ASAP Destruction**: `StopSource` owns the pinned `StopState` observed by `StopToken` (`Copyable`). Keep the `StopSource` alive until any `with_stop_token(src.token())` sender completes (e.g., by checking `src.stop_requested()` or holding `src` across `block_on`).

**Related Guides:**
- [README.md](../README.md) — Quickstarts, layer selection matrix, and runnable examples
- [Compute Pipelines, Introspection & Register-Fused SIMD](compute-pipelines-and-simd.md) — Heartbeat fork-join, standalone `perno_compute.pipeline`, `comptime_run`, `Tracing`, and `perno_compute.simd`
- [Fibers, Resilience & Deterministic Simulation Testing](fibers-resilience-and-dst.md) — Layer-1 `FiberExecutor` / `Io` / `IoGroup`, `perno.resilience`, and `SimProactor` DST
- [Memory, Cross-Platform Proactors, Packaging & GPU](memory-packaging-and-gpu.md) — Hybrid `SlabAllocator[STATS]`, `TimingWheel`, `CalibratedClock`, `pixi-build-mojo`/`.mojoc` packaging, and optional last-layer `perno_gpu`
- [DESIGN.md](../DESIGN.md) — Full living architecture & ABI specification
