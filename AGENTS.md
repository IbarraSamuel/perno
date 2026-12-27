# AGENTS.md — Perno (`perno`)

Guide for AI coding agents **consuming** `perno` in Mojo applications and **contributing** to this repository.

## 1. Package Overview & Ecosystem Selection

`perno` is the base layer of the Perno stack: a zero-allocation, thread-per-core async I/O runtime (`io_uring` / `kqueue` / opt-in `epoll`), stackful fibers, deterministic simulation testing (`SimProactor`), and Chase-Lev Heartbeat parallel compute in pure Mojo `1.3.0`.

Pick the highest layer that fits your task:

| Package | Repo | Use When You Need |
| :--- | :--- | :--- |
| **`perno`** *(this repo)* | `IbarraSamuel/perno` | Custom TCP/UDP/Unix/file/subprocess async I/O, RPC, DST, or parallel compute |
| **`perno-tls`** | `IbarraSamuel/perno-tls` | OpenSSL 3.x TLS 1.2/1.3, mTLS, ALPN, SNI hot reload, `MaybeTlsStream` |
| **`perno-http`** | `IbarraSamuel/perno-http` | Raw HTTP/1.1 & HTTP/2 server, pooled client, Sans-I/O codecs (optional `perno-compress`, `perno-ws`) |
| **`perno-web`** | `IbarraSamuel/perno-web` | Web framework: routing, typed extractors, middleware, JSON, WS/SSE, OpenAPI 3.1, auth (optional `perno-web-mojn`) |

Optional siblings inside this repo (see their own `AGENTS.md`):
- [`perno_compute/AGENTS.md`](perno_compute/AGENTS.md) — compute DAGs, tracing, and register-fused SIMD.
- [`perno_gpu/AGENTS.md`](perno_gpu/AGENTS.md) — experimental/deferred Modular MAX GPU bridge.

## 2. Installation & Environment Constraints

```toml
[workspace]
name = "my-app"
version = "0.2.0"
channels = ["https://conda.modular.com/max/", "conda-forge"]
platforms = ["osx-arm64", "linux-64", "linux-aarch64"]
preview = ["pixi-build"]

[dependencies]
mojo = "==1.3.0"
perno = { git = "https://github.com/IbarraSamuel/perno", tag = "v1.3.2" }
```

- **Exact compiler pin:** `.mojoc` precompiled archives require `mojo ==1.3.0`. Never relax to a range.
- **Supported platforms:** `osx-arm64` (`kqueue`), `linux-64` and `linux-aarch64` (`io_uring`).
- **Linux containers / restricted seccomp:** If `io_uring_setup` returns `EPERM`, Perno fails loudly with `IoError.EPOLL_FALLBACK_REQUIRED` (`-1001`). Set `PERNO_ALLOW_EPOLL_FALLBACK=1` to explicitly opt into `EpollProactor`.

## 3. Consumer Guide — Public API & Imports

- **Tier 1 (`from perno import ...`)** — curated prelude (`53/55` cap):
  - Entry & runtime: `run`, `sim_run`, `SimRunResult`, `Runtime`, `RuntimeConfig`, `RuntimeHandle`, `ComputePool`, `TaskPriority`, `FiberIo`, `IoGroup`, `ScopedIoGroup`, `TaskTracker`, `LocalRc`.
  - I/O & guards: `TcpListener`, `TcpStream`, `RecvStream`, `UdpSocket`, `File`, `OpenOptions`, `UnixListener`, `UnixStream`, `Child`, `Command`, `AsyncPipe`, `Stdio`, `async_stdin`, `async_stdout`, `async_stderr`, `ClosingFile`, `ClosingListener`, `ClosingPipe`, `ClosingStream`, `ClosingUdpSocket`, `ClosingUnixListener`, `ClosingUnixStream`, `SockAddr`.
  - Time, errors & cancellation: `Duration`, `Interval`, `MissedTickBehavior`, `IoError`, `IoErrorContext`, `StopSource`, `StopToken`, `TimeoutStopGuard`.
  - Fiber sync: `AsyncMutex`, `AsyncRwLock`, `AsyncSemaphore`, `BoundedChannel`, `Broadcast`, `Notify`, `OneshotChannel`, `Watch`, `oneshot_channel`.
- **Opt-in core submodules (Tier 1):**
  - `perno.bytes` — refcounted wire buffers (`Bytes`, `BytesMut`, `BufChain`) and SIMD scanners (`validate_utf8`, `memchr`, `memrchr`, `find_crlf`, `find_crlf_crlf`, `find_subslice`, `ascii_to_lower`).
  - `perno.service` — zero-vtable `Service`, `Layer`, `MakeService`, `SharedMakeService`, `LayeredMakeService`, `StackLayer`, `ServiceBuilder`, `service_fn`, `map_request`, `map_response`.
  - `perno.resilience` — `StopToken`-aware `retry`, `timeout`, `fallback`, `recover`, `race`, `hedged_race`, `sleep_stoppable`, `TokenBucket`, `GcraRateLimiter`, `Bulkhead`, plus Layer-0 sender stages (`perno.resilience.senders`).
  - `perno.introspect` — `FiberSnapshot`, `HdrLatencyHistogram`, `RuntimeMetricsSnapshot`, `dump_executor_fibers`.
- **Tier 2 (`from perno.spi import ...`)** — systems interface for libraries/custom proactors: `AnyIo`, `CoreShard`, `FiberExecutor`, `ProactorIo`, `SimProactor`, `SimFaultConfig`, `DefaultProactor`, `SlabAllocator`, `TimingWheel`, `BufLease`, `InFlightOp`, `ClosingTempFile`, `Send`, `SendInt`, `SendString`, `SendBytes`, `SendList`, `SendOptional`, `SendResult`, `Just`, `Then`, `group`, `then`, `ShardedTcpListener`, `canonicalize`, `sendfile_to`.
- **Tier 3 (`from perno.experimental import ...`)** — evolving previews (`FiberSnapshot`, `UringTier`, `LinuxProactorKind`, `probe_linux_proactor_kind`).
- **DO NOT IMPORT** private modules: `perno._compat`, `perno.core.*`, `perno.proactor.*`, `perno.sched.*`, `perno.fiber.*`, `perno.io.*`, `perno.mem.*`, `perno.sync.*`, or any `_*` symbol. Use Tier 1/2 facades only.

## 4. Consumer Guide — Essential Mojo 1.3.0 & Perno Patterns

- **Zero ambient TLS (`LD-5`):** Always pass `mut io: FiberIo[]` (or generic `mut io: I` with `I: Io`) explicitly; never stash `io` in globals.
- **One-line live execution:** `run(_entry)` boots `Runtime[DefaultProactor]`, runs `_entry(mut io: FiberIo[])`, and shuts down cleanly.
- **Multi-shard / compute execution:** Use `with Runtime(RuntimeConfig(num_p_shards=2)) as rt:` — `rt` is a `RuntimeHandle` that forwards `rt.run_fiber(...)`, `rt.parallel_reduce(...)`, etc. (note: `rt[]` when passing `mut Runtime` directly to helpers).
- **Linear `.closing(io)` guards:** Always consume `.closing(io)` with `with ... as h:`. `Closing*` guards are `not Deinitable`, and handles forward methods without needing `[]`.
- **Structured concurrency:** Create `var grp = IoGroup.for_io(io)`, spawn tasks with `grp.spawn(io, _fn)`, and finish with `grp^.wait_all_raising(io)`.
- **Deterministic tests:** Write protocol logic generic over `I: Io` or `FiberIo[SimProactor]` and run via `perno.sim_run(_entry, seed=..., faults=...)`; assert `res.zero_leaks` and `res.open_fds == 0`.
- **Service composition order:** In `perno.service`, `inner_layer | outer_layer` runs `outer_layer` **first** on request and **last** on response.
- **Ownership syntax:** Use modern Mojo 1.3.0 `def`, `var` for owned parameters, and `^` to move linear/non-`Copyable` values.

## 5. Common Compiler Errors & Traps

| Error / Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `abandoned without being explicitly destroyed` / `Closing* must be consumed` | Assigned `.closing(io)` without `with` | Wrap in `with res.closing(io) as h:` |
| `value was not consumed when an error is thrown` | Raising call runs while linear `Closing*` / `InFlightOp` is live | Keep all raising work inside the `with` block |
| `abandoned without being explicitly destroyed` on `BufLease` / `InFlightOp` | Linear DMA lease or op not released/drained | Use `with lease^.scope(rec) as data:` or `with InFlightOp.scope(...) as op:` |
| `value 'shard' cannot be consumed, because it is used later` | `CoreShard` destroyed while `FiberExecutor` / `ProactorIo` still borrows it | `deinit(exec^)` before `deinit(shard^)` |
| `does not conform to trait 'Send'` | Passing `!Send` value (`List[Int]`, `LocalRc`) to cross-shard channel | Use `SendInt`, `SendString`, `SendBytes`, `SendList`, `Bytes`, or `oneshot_channel` |
| Cannot pass `Span` to `recv` | Immutable `Span` passed where `MutSpan` / mutable buffer is required | Pass a mutable buffer / `MutSpan` |
| `IoError.EPOLL_FALLBACK_REQUIRED` (`-1001`) at runtime | Linux container seccomp blocks `io_uring_setup` | Set `PERNO_ALLOW_EPOLL_FALLBACK=1` |
| Import error for `CoreShard`, `SimProactor`, `SlabAllocator`, `Just` | Tried importing Tier-2 symbol from `perno` | Import from `perno.spi` |

## 6. Task-to-File Lookup Map

| If you need to... | Read | Runnable Example |
| :--- | :--- | :--- |
| Start with `run`, `Runtime`, TCP/UDP/File, sync, `sim_run` | `docs/getting-started.md` | `examples/tcp_echo.mojo`, `examples/udp_and_fs.mojo` |
| Debug a linear/origin/`Send`/error-mismatch compiler error | `docs/troubleshooting.md` | `tests/compile_fail/` |
| Build resilient RPCs (`retry`, `timeout`, `hedged_race`) or DST tests | `docs/fibers-resilience-and-dst.md` | `examples/rpc_timeout_cancel.mojo`, `examples/dst_protocol_test.mojo` |
| Write zero-vtable Layer-0 P2300 senders (`\|`, `&`, `group`) | `docs/layer0-p2300-and-linear-safety.md` | `examples/async_fanout_race.mojo` |
| Build parallel compute jobs, DAGs, or fused SIMD | `docs/compute-pipelines-and-simd.md` | `examples/parallel_quicksort.mojo`, `examples/parallel_analytics.mojo`, `examples/ergonomic_pipelines.mojo` |
| Tune slabs, timers, proactors, packaging, or `perno_gpu` | `docs/memory-packaging-and-gpu.md` | `examples/ai_sse_gateway.mojo` |
| Check benchmarks, footprint gates, or exact pin policy | `docs/benchmarks.md`, `docs/compatibility.md` | `examples/README.md` |

## 7. Contributor Guide — Repo Layout, Invariants & Verification

- **Layout:** `perno/` (core runtime), `perno_compute/` & `perno_gpu/` (sibling packages), `tests/` (unit, integration, `tests/compile_fail/`, `tests/test_docs.mojo`, `tests/support/alloc_spy.c`), `examples/`, `bench/`, `docs/`, `docs_site/`, `mkdocs.yml`, `scripts/build_docs_site.py`, `conda.recipe/`.
- **Hard CI invariants (see `CONTRIBUTING.md`):**
  1. **Zero warnings (`--Werror`)** across all builds, tests, examples, and doc snippets.
  2. **Zero hot-path heap allocations (`alloc_spy == 0`)** with `PERNO_REQUIRE_ALLOC_SPY=1`.
  3. **Zero ambient TLS (`LD-5`) & zero `max`/`std.python` in `perno/` (`LD-6`)**, enforced by `pixi run bench-footprint`.
  4. **Tier-1 prelude budget `<= 55` symbols** (`pixi run test-prelude`, currently `53/55`).
  5. **Formatting:** Run `pixi run format`; CI checks `git diff --exit-code`.
  6. **Doc tests (`tests/test_docs.mojo`):** Scans `README.md`, `perno_compute/README.md`, `docs/*.md`, and `examples/*.mojo`. Every untagged ` ```mojo ` fence MUST compile cleanly with `--Werror`. Use `<!-- doc-test: fragment -->` for syntax snippets and `<!-- doc-test: compile-fail -->` for negative tests. Thresholds: `compiled >= 30`, `compile_fail >= 8`, `examples >= 10`.
  7. **Unified MkDocs portal:** `mkdocs.yml` lists an explicit `nav:` for `docs/*.md`. Do **not** add new files under `docs/` without updating `mkdocs.yml`. Test locally with `python3 scripts/build_docs_site.py --repos-dir .. --output build/docs-site && mkdocs build --strict`.
- **Key verification commands:**
  - `pixi run test-all` — full core suite (unit, DST, compile-fail, cross, docs, prelude, `.mojoc`).
  - `pixi run test-docs` — compile all scanned markdown blocks and examples.
  - `pixi run test-prelude` — Tier-1 export count and leak check.
  - `pixi run test-compile-fail` — all linear/origin/`Send` negative fixtures.
  - `pixi run test-asan` / `pixi run test-tsan` — sanitizer suites.
  - `pixi run bench-footprint` — `.mojoc`/binary size caps plus `LD-5`/`LD-6` grep audit.
  - `pixi run test-pipeline` / `test-simd` / `test-mojoc-compute` — `perno_compute`.
  - `pixi run test-gpu` / `test-gpu-pipeline` / `test-mojoc-gpu` — `perno_gpu`.
  - `pixi run format` — format Mojo sources.
