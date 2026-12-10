# Troubleshooting & Compiler-Error Cookbook

Perno turns whole classes of async runtime bugs—leaked file descriptors, use-after-free on in-flight DMA buffers, dangling proactor references, cross-shard `!Send` data races, and mismatched error types—into **compile-time errors**.

Every recipe below maps directly to Perno's negative compile-fail test suite (`tests/compile_fail/`, verified via `pixi run test-compile-fail`).

> **Related Guides:** [Getting Started](getting-started.md) · [Layer-0 P2300 & Linear Safety](layer0-p2300-and-linear-safety.md) · [Fibers, Resilience & DST](fibers-resilience-and-dst.md) · [Compatibility & Packaging](../COMPATIBILITY.md)

---

## 1. Dropping or Raising Over a Linear `Closing*` Guard (`not Deinitable`)

- **Fixtures:** `fail_drop_closing_{stream,listener,file,udp_socket,unix_stream,unix_listener,pipe}.mojo`, `fail_raise_over_closing_{stream,file,udp_socket}.mojo`
- **Compiler diagnostics:**
  - `abandoned without being explicitly destroyed`
  - `ClosingStream / ClosingTcpStream must be consumed` (or `ClosingListener`, `ClosingFile`, `ClosingUdpSocket`, `ClosingUnixStream`, `ClosingUnixListener`, `ClosingPipe`)
  - `value was not consumed when an error is thrown`
- **Cause:** `Closing*` guards are linear (`not Deinitable`). Assigning `var g = stream^.closing(io)` without a `with` block—or calling a raising operation before consuming `g`—leaves an unclosed FD path.

**Broken:**
<!-- doc-test: compile-fail -->
```mojo
from perno import SockAddr, TcpListener
from perno.spi import ProactorIo, SimProactor


def main() raises:
    var sim = SimProactor()
    var io = ProactorIo(sim)
    var g = TcpListener.bind(io, SockAddr.localhost(0)).closing(io)
    _ = g
```

**Fixed:** Always consume `.closing(io)` via a `with` block so `__exit__` closes the descriptor on both normal return and `raise`:

```mojo
from perno import SockAddr, TcpListener
from perno.spi import ProactorIo, SimProactor


def main() raises:
    var sim = SimProactor()
    var io = ProactorIo(sim)
    with TcpListener.bind(io, SockAddr.localhost(0)).closing(io) as listener:
        _ = listener.local_addr()
```

---

## 2. Dropping or Unwinding Over `InFlightOp` / `OwnedInFlightOp` / `ScopedInFlightOp`

- **Fixtures:** `fail_drop_inflight.mojo`, `fail_raise_over_inflight.mojo`, `fail_drop_owned_inflight.mojo`, `fail_drop_scoped_inflight.mojo`
- **Compiler diagnostics:**
  - `abandoned without being explicitly destroyed`
  - `InFlightOp must be consumed` / `OwnedInFlightOp must be consumed` / ``ScopedInFlightOp must be consumed via a `with` statement``
  - `value was not consumed when an error is thrown`
- **Cause:** A kernel DMA operation may still be reading or writing your stack/heap buffer if you return or `raise` without calling `await_complete(...)`, `cancel_and_drain(...)`, or `cancel_to_quarantine(...)`.

**Broken:**
<!-- doc-test: compile-fail -->
```mojo
from std.collections import Array
from std.memory import Pointer

from perno.spi import InFlightOp, OpKind, SimProactor


def main() raises:
    var sim = SimProactor()
    var buf = Array[UInt8, 16](fill=UInt8(0))
    var ptr = Pointer(to=buf[0]).unsafe_origin_cast[MutUntrackedOrigin]()
    var op = InFlightOp[MutUntrackedOrigin, SimProactor](
        ptr, 16, Int32(0), OpKind.RECV
    )
    _ = op
    _ = buf
```

**Fixed:** Consume `InFlightOp` with `op^.await_complete(proactor, worker)` or `op^.cancel_and_drain(proactor, worker)`, or use `with InFlightOp.scope(...) as op:`:

```mojo
from std.collections import Array
from std.memory import Pointer

from perno.spi import InFlightOp, OpKind, SimProactor, WorkerHandle


def main() raises:
    var sim = SimProactor()
    var now_ns: UInt64 = 0
    var wh = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUntrackedOrigin](), UInt16(0)
    )
    var buf = Array[UInt8, 16](fill=UInt8(0))
    var ptr = Pointer(to=buf[0]).unsafe_origin_cast[MutUntrackedOrigin]()
    with InFlightOp.scope(ptr, 16, Int32(0), sim, wh, OpKind.RECV) as op:
        _ = op[].header_ptr()
    _ = now_ns
    _ = buf
```

---

## 3. Leaking or Use-After-Release of `BufLease` & Linear Combinators

- **Fixtures:** `fail_drop_buf_lease.mojo`, `fail_buf_lease_uaf.mojo`, `fail_drop_buf_lease_scope.mojo`, `fail_drop_just_buf_lease.mojo`, `fail_drop_then_just_buf_lease.mojo`, `fail_drop_select_value_buf_lease.mojo`, `fail_drop_fallback_stage_buf_lease.mojo`
- **Compiler diagnostics:**
  - `abandoned without being explicitly destroyed` / `BufLease must be returned via release`
  - `uninitialized value` (`lease` used after `lease^.release(recycler)`)
  - `Just[T] holding a linear non-Deinitable value` / `SelectValue holding a linear non-Deinitable value` / `FallbackStage holding a linear non-Deinitable secondary sender`
- **Cause:** `BufLease` is a linear handle into a proactor buffer ring. Moving it with `lease^` invalidates `lease`, and senders carrying `BufLease` propagate `not Deinitable` conditionally.

**Broken:**
<!-- doc-test: compile-fail -->
```mojo
from std.collections import Array
from std.memory import Pointer

from perno.spi import BufLease, BufferRecycler


struct DummyRec(BufferRecycler, Defaultable):
    def __init__(out self):
        pass

    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        pass


def main():
    var rec = DummyRec()
    var backing: Array[UInt8, 4] = [1, 2, 3, 4]
    var ptr = Pointer(to=backing[0]).unsafe_origin_cast[MutUntrackedOrigin]()
    var lease = BufLease(UInt16(0), UInt16(1), ptr, 4, UInt32(0))
    lease^.release(rec)
    _ = lease.as_span()
    _ = backing[0]
```

**Fixed:** Use `with lease^.scope(recycler) as data:` (or extract needed bytes before `lease^.release(recycler)`):

```mojo
from std.collections import Array
from std.memory import Pointer
from std.testing import assert_equal

from perno.spi import BufLease, BufferRecycler


struct DummyRec(BufferRecycler, Defaultable):
    var recycled: Int

    def __init__(out self):
        self.recycled = 0

    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        self.recycled += 1


def main() raises:
    var rec = DummyRec()
    var backing: Array[UInt8, 4] = [1, 2, 3, 4]
    var ptr = Pointer(to=backing[0]).unsafe_origin_cast[MutUntrackedOrigin]()
    var lease = BufLease(UInt16(0), UInt16(1), ptr, 4, UInt32(0))
    with lease^.scope(rec) as data:
        assert_equal(data[0], UInt8(1))
    assert_equal(rec.recycled, 1)
    _ = backing[0]
```

---

## 4. `BL-07` Origin Escape (`FiberExecutor` / `ProactorIo` Outliving `CoreShard`)

- **Fixtures:** `fail_escape_proactor_fiber_executor.mojo`, `fail_escape_proactor_fiber_executor_sim.mojo`, `fail_escape_proactor_io.mojo`, `fail_escape_proactor_io_shard.mojo`
- **Compiler diagnostics:**
  - `value 'shard' cannot be consumed, because it is used later`
  - `deinit(shard^)` (or `deinit(sim^)`)
- **Cause:** `FiberExecutor[origin, P]` and `ProactorIo[origin, P]` track the `MutOrigin` of their borrowed `CoreShard` or `Proactor`. Destroying the `CoreShard` or `Proactor` while `exec` or `io` is still alive is rejected at compile time.

**Broken:**
<!-- doc-test: compile-fail -->
```mojo
from perno.spi import CoreShard, FiberExecutor, SimProactor


def main():
    var shard = CoreShard[SimProactor]()
    var exec = FiberExecutor(shard)
    deinit(shard^)
    _ = exec
```

**Fixed:** Always tear down `exec` / `io` before destroying `shard` / `proactor`:

```mojo
from perno.spi import CoreShard, FiberExecutor, FiberIo, SimProactor


def main() raises:
    var shard = CoreShard[SimProactor]()
    var exec = FiberExecutor(shard)

    def _job(mut io: FiberIo[SimProactor]) -> Int:
        return 1

    _ = exec.run_fiber(_job)
    deinit(exec^)
    deinit(shard^)
```

---

## 5. Cross-Shard `!Send` Violation

- **Fixtures:** `fail_send_nonsend.mojo`, `fail_send_local_oneshot.mojo`, `fail_send_local_rc.mojo`, `fail_send_optional_nonsend.mojo`
- **Compiler diagnostics:**
  - `does not conform to trait 'Send'`
  - `SendOptional` / `has 'Send' type`
- **Cause:** Cross-shard channels (`CoreMpscChannel`, `CoreSpscChannel`, `oneshot_channel`) require `T: Send`. Shard-local primitives (`LocalRc[T]`, `local_oneshot_channel`, raw pointers, `Local*` sync types) intentionally do not implement `Send` or `Sync`.

**Broken:**
<!-- doc-test: compile-fail -->
```mojo
from perno.spi import Send


def _require_send[T: Send](var x: T):
    _ = x^


def main():
    var non_send_list = List[Int]()
    _require_send(non_send_list^)
```

**Fixed:** Use Perno's cross-shard `Send` types (`SendInt`, `SendScalar`, `SendString`, `SendBytes`, `SendList[T]`, `SendOptional[T]`, `SendResult[V, E]`, `Bytes`, `Duration`, `IoError`, `StopToken`) or `oneshot_channel`:

```mojo
from std.testing import assert_equal

from perno import oneshot_channel
from perno.spi import Send, SendInt


def _require_send[T: Send](var x: T) -> T:
    return x^


def main() raises:
    var v = _require_send(SendInt(7))
    assert_equal(v.value, 7)

    var tx, rx = oneshot_channel[SendInt]()
    tx^.send(SendInt(99))
    var got = rx.try_recv()
    assert_equal(got.or_else(SendInt(0)).value, 99)
```

---

## 6. Passing an Immutable `Span` to `recv`

- **Fixture:** `fail_immut_span_recv.mojo`
- **Compiler diagnostics:**
  - `no matching method in call to 'recv'`
  - `cannot be converted from 'Span[UInt8, ImmStaticOrigin]'`
- **Cause:** `TcpStream.recv(io, buf)` requires a mutable `Span[mut=True, UInt8, _]` (`MutSpan[UInt8, _]`). Passing a read-only `StaticString.as_bytes()` fails at compile time.

**Broken:**
<!-- doc-test: compile-fail -->
```mojo
from perno import TcpStream
from perno.spi import EagerIo


def _bad_recv(mut io: EagerIo, mut stream: TcpStream) raises:
    var ro = StaticString("immutable-buffer").as_bytes()
    _ = stream.recv(io, ro)


def main():
    pass
```

**Fixed:** Allocate a mutable buffer (`List[UInt8]` or `Array[UInt8, N]`) and pass `Span(buf)`:

```mojo
from perno import TcpStream
from perno.spi import EagerIo


def _good_recv(mut io: EagerIo, mut stream: TcpStream) raises -> Int:
    var buf = List[UInt8](length=64, fill=UInt8(0))
    return stream.recv(io, Span(buf))


def main():
    pass
```

---

## 7. Mismatched `Error` Types in Layer-0 Combinators

- **Fixtures:** `fail_when_all_error_mismatch.mojo`, `fail_with_timeout_error_mismatch.mojo`, `fail_io_select_error_mismatch.mojo`, `fail_let_value_error_mismatch.mojo`
- **Compiler diagnostics:**
  - `constraint failed`
  - `WhenAll requires S1.Error == S2.Error` / `WithTimeout requires S.Error == IoError` / `IoSelect requires S1.Error == S2.Error` / `LetValue requires S.Error == SOut.Error`
- **Cause:** Layer-0 combinators enforce exact compile-time `Error` type equality (`IoError` vs `Error`).

**Broken:**
<!-- doc-test: compile-fail -->
```mojo
from perno.spi import Just, JustError, WhenAll


def main():
    var a = JustError[String, Int](String("boom"))
    var b = Just[Int](1)
    var both = WhenAll(a^, b^)
    _ = both^
```

**Fixed:** Align both branches' `Error` types (for example, `JustError[IoError, Int]` paired with `Just[Int, IoError]`):

```mojo
from perno import IoError
from perno.spi import CoreShard, Just, JustError, SimProactor, WhenAll


def main() raises:
    var shard = CoreShard[SimProactor]()
    var a = Just[Int](10)
    var b = Just[Int](32)
    var pair = shard.block_on(WhenAll(a^, b^))
    _ = pair[0] + pair[1]
    _ = JustError[IoError, Int](IoError.INVAL)
```

---

## 8. Moving a Pinned `OperationState`

- **Fixture:** `fail_move_opstate.mojo`
- **Compiler diagnostics:**
  - `Movable` / `cannot transfer value`
- **Cause:** `OperationState` holds a 32-byte `IntrusiveOpHeader` registered with the proactor or `TimingWheel` by raw pointer. Moving it after `connect()` would corrupt intrusive pointers, so concrete `OpState` structs are `not Movable`.

**Broken:**
<!-- doc-test: compile-fail -->
```mojo
from perno.spi import Just, Receiver, WorkerHandle


struct NoopRecv(Receiver, Defaultable):
    def __init__(out self):
        pass

    def set_value[T: Movable](deinit self, mut w: WorkerHandle, var v: T):
        pass

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut w: WorkerHandle, var e: E):
        pass

    def set_stopped(deinit self, mut w: WorkerHandle):
        pass


def main():
    var op = Just(1).connect(NoopRecv())
    var moved = op^
    _ = moved
```

**Fixed:** Let `CoreShard.block_on(...)` or `PinnedSlot` construct and pin the `OperationState` in place:

```mojo
from std.testing import assert_equal

from perno.spi import CoreShard, Just, SimProactor


def main() raises:
    var shard = CoreShard[SimProactor]()
    var v = shard.block_on(Just(42))
    assert_equal(v, 42)
```

---

## 9. `LD-3`: `IoError.EPOLL_FALLBACK_REQUIRED` (`-1001`) on Restricted Linux Kernels

- **Cause:** Under Locked Decision 3 (`LD-3`), `IoUringProactor` **never silently falls back** to `epoll` when `io_uring_setup` fails with `EPERM`, `ENOSYS`, or `EOPNOTSUPP` (such as inside default Docker seccomp containers).
- **Fix:** Opt in explicitly via `ProactorConfig(allow_epoll_fallback=True)` or set `PERNO_ALLOW_EPOLL_FALLBACK=1` in the environment when using `with_default_runtime` / `run_with_linux_proactor` (both in `perno.spi`).

---

## 10. Tier-1 `perno` vs Tier-2 `perno.spi` & `perno_compute` Import Errors

- **Cause:** Starting in `Gap 13.8`, `perno/__init__.mojo` exports only the curated Tier-1 application prelude (53/55 allowlisted symbols: `run`, `sim_run`, `Runtime`, `RuntimeConfig`, `FiberIo`, `IoGroup`, `ScopedIoGroup`, `TcpListener`, `TcpStream`, `UdpSocket`, `File`, `Closing*`, `Duration`, `IoError`, `StopSource`, `StopToken`, `TimeoutStopGuard`, `LocalRc`, `AsyncMutex`, `Broadcast`, `OneshotChannel`, etc.), and compute DAGs / numeric SIMD live in standalone Option-A package `perno_compute/`.
- **Fix:**
  - Import systems-level primitives (`AnyIo`, `ShardedTcpListener`, `SpinLock`, `Send`/`Sync`, `SplittableStream`, `AsyncClose`, `AsyncWriteVectored`, `fill_random`/`random_u64`, `canonicalize`, `sendfile_to`, `resolve_host_with`, `CoreShard`, `FiberExecutor`, `Proactor`, `DefaultProactor`, `SimProactor`, `SlabAllocator`, `StatsSlabAllocator`, `TimingWheel`, `CalibratedClock`, `IntrusiveOpHeader`, `WorkerHandle`, `BufLease`, `InFlightOp`, `Just`, `Then`, `split_disjoint_mut`, `with_default_runtime`) from `perno.spi`.
  - Import compute DAGs (`pipeline`), DAG introspection/tracing (`introspect`), and numeric SIMD (`simd`) from `perno_compute.{pipeline,introspect,simd}` (with `-I perno_compute` or `perno_compute.mojoc`); portable SIMD byte scanners (`validate_utf8`, `memchr`, `find_crlf`, `find_crlf_crlf`, `find_subslice`, `ascii_to_lower`) live in core `perno.bytes`.
