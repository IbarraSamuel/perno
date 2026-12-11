# Getting Started with Perno

**Perno** is a thread-per-core, zero-allocation async I/O and compute runtime written in pure Mojo 1.3. This guide walks through Perno's **Layer-1 stackful fiber API** from the curated Tier-1 prelude (`from perno import ...`).

> **Related Guides:** [README](../README.md) · [Troubleshooting & Compiler Errors](troubleshooting.md) · [Fibers, Resilience & DST](fibers-resilience-and-dst.md) · [Layer-0 P2300 & Linear Safety](layer0-p2300-and-linear-safety.md) · [Compute Pipelines & SIMD](compute-pipelines-and-simd.md) · [Compatibility & Packaging](../COMPATIBILITY.md)

---

## 1. Installation & API Tiers

Add Perno to your `pixi.toml` using `pixi-build-mojo`:

```toml
[workspace]
name = "my-app"
version = "0.2.0"
channels = ["https://conda.modular.com/max-nightly/", "conda-forge"]
platforms = ["osx-arm64", "linux-64", "linux-aarch64"]
preview = ["pixi-build"]

[dependencies]
mojo = "==1.3.0.dev2026120805"
perno = { git = "https://github.com/IbarraSamuel/perno", rev = "<commit-sha>" }
```

Perno organizes its exports across three stability tiers (see [COMPATIBILITY.md](../COMPATIBILITY.md)):
- **`perno` (Tier 1, 53/55 allowlisted symbols)**: Curated application prelude (`run`, `sim_run`, `Runtime`, `RuntimeConfig`, `FiberIo`, `IoGroup`, `ScopedIoGroup`, `TcpListener`, `TcpStream`, `UdpSocket`, `File`, `UnixListener`, `UnixStream`, `Command`, `Closing*` guards, `Duration`, `IoError`, `StopSource`, `StopToken`, `TimeoutStopGuard`, `LocalRc`, `AsyncMutex`, `AsyncRwLock`, `Broadcast`, `OneshotChannel`, etc.), plus core opt-in submodules (`perno.bytes`, `perno.service`, `perno.resilience`, `perno.introspect`).
- **`perno.spi` (Tier 2)**: Systems Programming Interface (`AnyIo`, `ShardedTcpListener`, `SpinLock`, `Send`/`Sync`, `SendList`/`SendResult`, `fill_random`/`random_u64`/`constant_time_eq`/`secure_zero`, `CidrRange`, `ClosingTempFile`/`TempFileHandle`, `remove_file_at`/`remove_dir_at`, `O_EXCL`/`AT_REMOVEDIR`, `AsyncClose`, `SplittableStream`, `AsyncWriteVectored`, `MakeService`/`SharedMakeService`/`LayeredMakeService`, `canonicalize`, `sendfile_to`, `resolve_host_with`, `CoreShard`, `FiberExecutor`, `Proactor`, `SlabAllocator`, `TimingWheel`, `IntrusiveOpHeader`, `WorkerHandle`, `BufLease`, `InFlightOp`, `Just`, `Then`, `split_disjoint_mut`).
- **`perno.experimental` (Tier 3)**: Diagnostic and kernel previews (`FiberSnapshot`, `UringTier`, `probe_linux_proactor_kind`).
- **Standalone sibling packages (Option A)**: `perno_compute/` (`perno_compute.{pipeline,simd,introspect}` for compute DAGs & numeric SIMD) and optional deferred `perno_gpu/` (MAX GPU bridge).

---

## 2. Your First Async Fiber (`perno.run`)

`perno.run` boots a `Runtime` on `DefaultProactor` (`kqueue` on macOS, `io_uring` on Linux), executes your entry closure inside a pooled stackful fiber, and shuts down cleanly on return or error.

Notice that Perno has **zero ambient TLS** (`LD-5`): your fiber receives `mut io: FiberIo[]` explicitly in registers.

```mojo
from std.testing import assert_equal

from perno import Duration, FiberIo, run


def main() raises:
    def _app(mut io: FiberIo[]) raises -> Int:
        io.sleep(Duration.ms(10))
        return 42

    var answer = run(_app)
    assert_equal(answer, 42)
    print("answer =", answer)
```

---

## 3. Multi-Shard `Runtime` & `RuntimeHandle`

Use `with Runtime(RuntimeConfig(...)) as rt:` when you want to launch multiple fibers, run parallel compute (`parallel_reduce` / `compute`), or host a multi-shard server. `Runtime.__enter__` returns a zero-cost `RuntimeHandle` that forwards methods directly without needing `[]` dereferencing (`rt.run_fiber(...)`, `rt.parallel_reduce(...)`).

```mojo
from std.testing import assert_equal

from perno import Duration, FiberIo, Runtime, RuntimeConfig


def main() raises:
    var sum_val: Int
    var fiber_val: Int

    with Runtime(RuntimeConfig(num_p_shards=2)) as rt:
        def _chunk(lo: Int, hi: Int) -> Int:
            var acc = 0
            for i in range(lo, hi):
                acc += i
            return acc

        def _add(a: Int, b: Int) -> Int:
            return a + b

        sum_val = rt.parallel_reduce(0, 100, 0, _chunk, _add)

        def _task(mut io: FiberIo[]) raises -> Int:
            io.sleep(Duration.ms(5))
            return 7

        fiber_val = rt.run_fiber(_task)

    assert_equal(sum_val, 4950)
    assert_equal(fiber_val, 7)
    print("sum =", sum_val, "fiber =", fiber_val)
```

---

## 4. TCP Echo Server with `Closing*` Guards & `IoGroup`

Every Perno I/O handle supports `.closing(io)`, which returns a **linear (`not Deinitable`)** `Closing*` guard. Wrapping it in `with ... as handle:` guarantees the underlying file descriptor closes automatically on normal exit, `break`, or `raise`. Like `RuntimeHandle`, `ListenerHandle` and `StreamHandle` support `[]`-free method forwarding (`listener.local_addr()`, `conn.send_all(...)`).

`IoGroup.for_io(io)` (or `with io.scope() as grp:`) manages structured child fibers and reaps completed tasks in O(1).

```mojo
from std.testing import assert_equal

from perno import (
    FiberIo,
    IoGroup,
    SockAddr,
    TcpListener,
    TcpStream,
    run,
)


def main() raises:
    def _echo_app(mut io: FiberIo[]) raises -> Int:
        with TcpListener.bind(io, SockAddr.localhost(0)).closing(
            io
        ) as listener:
            var addr = listener.local_addr()
            var grp = IoGroup.for_io(io)
            var echoed = 0

            def _server(mut sio: FiberIo[]) raises {var listener, mut echoed}:
                with listener.accept(sio).closing(sio) as conn:
                    var rstream = conn.recv_stream()
                    while case .some(var chunk) = rstream.next_scoped(sio):
                        with chunk^ as data:
                            echoed += conn.send_all(sio, data)

            grp.spawn(io, _server)

            with TcpStream.connect(io, addr).closing(io) as client:
                _ = client.send_all(io, "hello-perno")
                var reply = List[UInt8](length=11, fill=UInt8(0))
                client.recv_exact(io, Span(reply))
                assert_equal(
                    StringSpan(unsafe_from_utf8=Span(reply)), "hello-perno"
                )

            grp^.wait_all_raising(io)
            return echoed

    var total = run(_echo_app)
    assert_equal(total, 11)
    print("echoed =", total)
```

---

## 5. UDP Datagrams & Async File I/O

`UdpSocket` and `File` follow the same `.closing(io)` pattern and zero-copy `Span` / `StringSpan` APIs (for TOCTOU-free directory traversal, symlink rejection, and temp-file spooling, `OpenOptions.create_new(0o600)` (`O_EXCL | O_NOFOLLOW`), `File.{open_dir,open_at,create_unique_at}`, linear `ClosingTempFile`, dirfd-relative `remove_file_at`, and off-reactor `canonicalize(io, path)` in `perno.spi` build on the same `Io` trait — see `examples/udp_and_fs.mojo`):

```mojo
from std.os import remove
from std.os.path import exists
from std.testing import assert_equal, assert_true

from perno import (
    Duration,
    FiberIo,
    File,
    OpenOptions,
    SockAddr,
    UdpSocket,
    run,
)


def main() raises:
    var path = String("/tmp/perno_getting_started_demo.dat")

    def _io_demo(mut io: FiberIo[]) raises {imm path} -> Int:
        # 1. Event-driven proactor UDP ping-pong
        with UdpSocket.bind(io, SockAddr.localhost(0)).closing(io) as srv:
            var srv_addr = srv.local_addr()
            with UdpSocket.bind(io, SockAddr.localhost(0)).closing(io) as cli:
                _ = cli.send_to(io, "ping", srv_addr)
                var buf = List[UInt8](length=16, fill=UInt8(0))
                var pkt = srv.recv_from_timeout(
                    io, Span(buf), Duration.ms(500)
                )
                assert_equal(pkt[0], 4)
                assert_equal(
                    StringSpan(unsafe_from_utf8=Span(buf)[0 : pkt[0]]), "ping"
                )

        # 2. Async file write, sync, and read
        var opts = OpenOptions.read_write_create().with_mode(0o600)
        with File.open(io, path, opts).closing(io) as f:
            var written = f.write_all_at(io, 0, "perno-file")
            assert_equal(written, 10)
            f.sync_all(io, full_sync=False)

        with File.open_read(io, path).closing(io) as f_ro:
            var meta = f_ro.metadata(io)
            assert_true(meta.is_file())
            var rx = List[UInt8](length=Int(meta.size), fill=UInt8(0))
            f_ro.read_exact_at(io, 0, Span(rx))
            assert_equal(
                StringSpan(unsafe_from_utf8=Span(rx)), "perno-file"
            )
            return len(rx)

    try:
        var n = run(_io_demo)
        assert_equal(n, 10)
        print("udp + file OK:", n)
    finally:
        if exists(path):
            try:
                remove(path)
            except:
                pass
```

---

## 6. Fiber-Native Synchronization (`AsyncMutex`, `Broadcast`, `oneshot_channel`)

Perno provides zero-TLS, fiber-aware synchronization primitives (`AsyncMutex`, `AsyncSemaphore`, `AsyncRwLock`, `Broadcast`, `Notify`, `Watch`, `BoundedChannel`, `OneshotChannel`) in the Tier-1 prelude:

```mojo
from std.memory import Pointer
from std.testing import assert_equal

from perno import AsyncMutex, Broadcast, FiberIo, run


def main() raises:
    def _sync_demo(mut io: FiberIo[]) raises -> Tuple[Int, Int]:
        var mu = AsyncMutex()
        var shared_counter = 0
        var bus = Broadcast[Int, 8]()
        var sub_a = bus.subscribe()
        var sub_b = bus.subscribe()

        var mu_ptr = Pointer(to=mu).unsafe_origin_cast[MutUntrackedOrigin]()
        var cnt_ptr = Pointer(to=shared_counter).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        with io.scope() as grp:
            for _ in range(4):
                def _worker(
                    mut sio: FiberIo[],
                ) raises {imm mu_ptr, imm cnt_ptr}:
                    var lk = sio.async_op(mu_ptr[].lock())
                    sio.yield_now()
                    cnt_ptr[] += 1
                    deinit(lk^)

                grp[].spawn(io, _worker)

        _ = bus.send(10)
        _ = bus.send(20)
        var a1 = io.async_op(sub_a.recv()).take_value()
        var a2 = io.async_op(sub_a.recv()).take_value()
        var b1 = io.async_op(sub_b.recv()).take_value()
        var b2 = io.async_op(sub_b.recv()).take_value()
        return (shared_counter, a1 + a2 + b1 + b2)

    var res = run(_sync_demo)
    assert_equal(res[0], 4)
    assert_equal(res[1], 60)
    print("sync OK:", res[0], res[1])
```

---

## 7. Deterministic Simulation Testing (`perno.sim_run`)

Write your protocol once against `FiberIo` (or generic `I: Io`), then test it under deterministic virtual time and end-of-run leak/FD invariant checking using `perno.sim_run`:

```mojo
from std.testing import assert_equal, assert_true

from perno import Duration, FiberIo, SockAddr, TcpListener, TcpStream, sim_run
from perno.spi import SimProactor


def main() raises:
    def _sim_protocol(mut io: FiberIo[SimProactor]) raises -> Int:
        var out = 0
        with TcpListener.bind(io, SockAddr.localhost(0)).closing(io) as srv:
            var addr = srv.local_addr()
            with io.scope() as grp:
                def _client(mut cio: FiberIo[SimProactor]) raises {imm addr}:
                    cio.sleep(Duration.secs(5))
                    with TcpStream.connect(cio, addr).closing(cio) as cli:
                        _ = cli.send_all(cio, "dst-ok")

                grp[].spawn(io, _client)
                with srv.accept(io).closing(io) as conn:
                    var buf = List[UInt8](length=6, fill=UInt8(0))
                    conn.recv_exact(io, Span(buf))
                    assert_equal(
                        StringSpan(unsafe_from_utf8=Span(buf)), "dst-ok"
                    )
                    out = len(buf)
        return out

    var res = sim_run(_sim_protocol, seed=UInt64(2026))
    assert_equal(res.value, 6)
    assert_true(res.zero_leaks)
    assert_equal(res.open_fds, 0)
    assert_true(res.virtual_now_ns >= Duration.secs(5).as_ns())
    print("sim_run OK: virtual_ms =", res.virtual_now_ns // UInt64(1_000_000))
```

---

## Next Steps

- Hit a linear-type, origin, or `Send` compiler error? See **[Troubleshooting & Compiler Errors](troubleshooting.md)**.
- Building zero-allocation protocol parsers? See **[Layer-0 P2300 & Linear Safety](layer0-p2300-and-linear-safety.md)**.
- Exploring `IoGroup`, `perno.resilience`, and fault-injected DST? See **[Fibers, Resilience & DST](fibers-resilience-and-dst.md)**.
- Parallel compute DAGs & register-fused numeric SIMD (`perno_compute`)? See **[Compute Pipelines & SIMD](compute-pipelines-and-simd.md)**.
