# Changelog

All notable changes to Perno are documented in this file.
Perno follows semantic versioning across lockstep `0.x` ecosystem releases (`perno`,
`perno_compute`, `perno_gpu`, `perno-tls`, `perno-http`, `perno-web`).

## [Unreleased]

## [v1.3.2] - 2026-12-22

Patch release for Mojo `1.3.0` (`package.version = "0.2.0"`).

### Fixed

- **Worker Thread Join ASAP Destruction Safety (`05f0a36`)**:
  - Pinned `self._shared` past `self._worker_thread.join()` in
    `GpuPipelineExecutor.__deinit__` and `shutdown()`
    (`perno_gpu/perno_gpu/pipeline.mojo`) so Mojo's ASAP field destruction cannot
    free `_GpuWorkerShared` and its pthread mutex/condvar while
    `_gpu_worker_entry` is waking from `pthread_cond_wait`.
  - Pinned `self._sync`, `self._stop_flag`, and `self._parked` past
    `self._thread.join()` in `HeartbeatMonitor.__deinit__`
    (`perno/sched/heartbeat.mojo`).
  - Explicitly called `exec.shutdown()` before dropping `bridge` and `shard` in
    `test_fused_gpu_pipeline_bridge_integration` (`tests/test_gpu_bridge.mojo`).

## [v1.3.1] - 2026-12-22

Patch release for Mojo `1.3.0` (`package.version = "0.2.0"`).

### Changed

- **Packaging (`pixi-build-mojo >=0.3.0,<1`)**:
  - Updated `pixi.toml`, `perno_compute/pixi.toml`, and `perno_gpu/pixi.toml` to
    require `pixi-build-mojo >=0.3.0,<1` with explicit `format = "precompiled"`
    under `[package.build.config.pkg]` so `.mojoc` precompiled packages continue
    to be emitted cleanly under `pixi-build-mojo 0.3.0+`.

### Fixed

- **Linux `io_uring` Split-Half Test FD-Reuse Race (`tests/test_io_api.mojo`)**:
  - Joined `_accept_six` before asserting `fcntl(fd6, F_GETFL, 0) < 0` in
    `test_p2_21a_owned_split_halves_drop_order_closes_fd` Order 6 so concurrent
    `accept()` completions on Linux `io_uring` cannot recycle `fd6` before the
    closed-FD assertion runs.
- **Cross-Thread `StopToken` Marshaling & Reactor Safety**:
  - Marshaled cross-thread `StopToken` callbacks onto the owning `CoreShard`
    (`66d4a1d`), packed `WorkerHandle` back to 64 B (`13df540`), clamped
    `TickPollHook.pending_poll_deadline_ns()` across all park paths, switched
    `FiberIo.io_now_ns()` to `CalibratedClock`, hardened `FiberExecutor`
    teardown (`bfb50a8`), zeroed full `sqe_stride` bytes for `SQE128`
    (`8abe702`), fixed `SimProactor` peer `send_waiters` cleanup and
    `RecvBufferedTimeoutOp` data preservation (`d3dd13f`), and fixed
    `DynamicBatcher` / `GpuPipelineExecutor` / `perno_compute` fallible
    `StopToken` propagation (`db4fdf6`, `3beb9eb`).
- **Core Runtime, Service & Offload Robustness**:
  - `CoreShard.block_on` and `perno.sched.ops.block_on` now invoke
    `LinearCancelable.release_on_cancel()` on reentrant rejection instead of
    leaking linear senders via `forget_deinit`.
  - `PureService` and `StopCheckService` now enforce `Deinitable` or
    `LinearCancelable` request bounds and unconditionally honor
    `StopToken.stop_requested()`.
  - `SpawnBlockingOp`, `SpawnBlockingStoppableOp`, and `AsyncComputeOp` now
    preserve user exception messages via `err_out` and shard/executor
    `take_last_offload_error()` while keeping zero-alloc `IoError` hot paths.
  - `LayeredMakeService.on_shard_shutdown` now delegates through
    `Layer.shutdown_wrapped` to `self._inner.on_shard_shutdown` for all
    built-in layers and composed `StackLayer` chains.
  - Documented `is_structurally_send[StaticString]()` exclusion (Mojo 1.3.0
    origin erasure on `T == StaticString` would unsoundly admit borrowed
    `StringSpan[origin_of(local)]`) and added zero-cost `SendStaticString`
    for `Send + Sync` immortal static strings inside `SendValue[T]`.
- **Mojo `1.3.0` Hygiene & Test Infrastructure**:
  - Migrated `MutUntrackedOrigin` / `ImmUntrackedOrigin` to
    `MutUnsafeUntrackedOrigin` / `ImmUnsafeUntrackedOrigin`.
  - Synced `tests/support/alloc_spy.c` with `KGEN_CompilerRT_AlignedFree` and
    `live_count` / `live_delta` tracking, added `test_core_p2300.mojo` and
    `test_resilience.mojo` to `test-tsan`, and enabled `--Werror` + `alloc_spy`
    on `test-challenger`.

## [v1.3.0] - 2026-12-20

Tagged at commit `14a2689` (package version `0.2.0`, aligned to stable Mojo
`1.3.0` (`421b1046`)).

### Added

- **`RuntimeHandle.serve_service_all_shards` & Unified Docs Portal (`14a2689`, `8364561`)**:
  - Forwarded `RuntimeHandle.serve_service_all_shards`, added GitHub issue/PR
    templates, unified MkDocs portal, and enabled README/sibling doc-tests.

### Changed

- **Stable Mojo `1.3.0` (`421b1046`) Toolchain Upgrade (`b76a915`, `460f062`)**:
  - Switched Conda channels to `https://conda.modular.com/max/` and pinned
    `mojo ==1.3.0` / `mojo-compiler ==1.3.0` across `pixi.toml` (including
    `test-pixi-build`), `perno_compute/pixi.toml`, `perno_gpu/pixi.toml`,
    `pixi.lock`, all `conda.recipe/recipe.yaml` files,
    `.github/workflows/ci.yml`, `perno/_compat/__init__.mojo`, and
    documentation.
  - Migrated to stabilized `enum` and `union` keywords across `perno/` and
    `perno_gpu/`, added explicit `MutOpaquePointer` imports from `std.memory`,
    and updated `pop.global_alloc` `Pointer` construction to `kgen_pointer=`.
- **Documentation & Benchmarks (`460f062`, `8364561`)**:
  - Refreshed `README.md`, `DESIGN.md`, `COMPATIBILITY.md`, and `docs/*.md` for
    stable Mojo `1.3.0` (`421b1046`), removing stale prerelease references and
    updating all quiet-host `-O3` (`alloc_spy == 0`) benchmark tables and
    footprint metrics (`bench-footprint`, `bench-micro`, `bench-l0`,
    `bench-macro`).

### Fixed

- **`Runtime.__init__` CheckLifetimes Field Initialization (`perno/sched/runtime.mojo`)**:
  - Initialized all `Runtime.__init__` fields before shard-setup loops to prevent
    a Mojo `1.3.0` `CheckLifetimes` spurious
    `OwnedPointer[HeartbeatMonitor].__deinit__` emission at loop exit.
- **Hot-Path `unsafe_from_address` Elimination (`perno/sync/mpsc.mojo`, `perno/mem/slab.mojo`, `perno/sched/worker.mojo`, `perno/fiber/{stack_pool,executor}.mojo`)**:
  - Eliminated hot-path `Pointer(unsafe_from_address=...)` null-check aborts in
    `VyukovMpscQueue`, `SlabAllocator`, `CoreShard` inbox drains, and
    `VirtualStack`/`FiberExecutor.spawn_fiber`, preserving leaf inlining and
    zero-allocation `-O3` performance on Mojo `1.3.0`.
- **`ReadinessAdapter` `connect_pending` / `EVFILT_READ` Race (`d839428`, `perno/proactor/readiness.mojo`)**:
  - Guarded inline read submissions while `connect_pending` is set and resolved
    `connect_pending` via `getsockopt(SO_ERROR)` at the start of
    `ReadinessAdapter.on_fd_event` before dispatching queued read waiters, so
    early `EVFILT_READ` (`EV_EOF`) delivery on a failed non-blocking connect no
    longer clears `SO_ERROR` and misreports `IoError.OK` instead of
    `ECONNREFUSED`.

## [0.2.0] - 2026-12-11

100% source-additive foundation release (`0` breaking changes to Tier-1 `perno` or
Tier-2 `perno.spi` signatures; Tier-1 prelude remains locked at **53 / 55** symbols).

### Added

- **Rate-Limiting Decision Metadata (`perno.resilience`)**:
  - `RateLimitDecision(Copyable, Equatable, Movable, Send, Sync, TrivialRegisterPassable, Writable)`
    carrying `{allowed, limit, remaining, retry_after_ns, reset_after_ns}` (`alloc_spy == 0`).
  - `GcraRateLimiter.{check, remaining, reset_after_ns}` and `TokenBucket.check` for
    single-pass quota/retry computation without double-refilling or exposing private state.
  - Explicit `Send, Sync` conformances on `GcraRateLimiter` and `TokenBucket`.
  - Switched `TokenBucket.acquire`, `GcraRateLimiter.acquire_n`, and all
    `circuit_breaker_call` overloads from `io.worker().now_ns()` to `io.io_now_ns()`.
- **TOCTOU-Free Async Temp-File & Spooling Primitives (`perno.io`, `perno.spi`)**:
  - 3-platform ABI-exact `O_EXCL` (`0x0800` macOS; `0x0080` Linux `x86_64` & `aarch64`)
    and `AT_REMOVEDIR` (`0x0080` macOS; `0x0200` Linux) re-exported in `perno.spi`.
  - `OpenOptions.exclusive`, `.with_exclusive(Bool)`, `.with_create_new(Bool)`, and
    `OpenOptions.create_new(mode=0o600)` (`O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC`).
  - `SimProactor` VFS `O_EXCL -> IoError.EXIST` enforcement across files, directories,
    and symlinks in both `virtual_file_open` and `virtual_file_open_at`.
  - Dirfd-relative `io_unlinkat(dirfd, rel_path, is_dir=False)` across `Proactor`
    (`submit_unlinkat_dirfd` on `IoUringProactor`, `ReadinessAdapter`/`BlockingFilePool`,
    `SimProactor`, `NoopProactor`), `Io`, `ProactorIo`, `FiberIo`, `EagerIo`, and `AnyIo`,
    exposed as `remove_file_at` and `remove_dir_at`.
  - `File.create_unique_at(io, dirfd, prefix, mode=0o600, max_attempts=32) -> Tuple[File, String]`
    seeded with 128-bit entropy from `io.io_fill_random` (deterministic under `SimProactor`).
  - Linear RAII `ClosingTempFile[io_origin, I]` (`not Deinitable`, auto-closes and
    `remove_file_at`-unlinks on normal and `raise` exits) with `TempFileHandle`,
    `.persist()`, `.into_parts()`, and `.cleanup()`.
- **Zero-Allocation IP / CIDR Primitives (`perno.io`, `perno.spi`)**:
  - `SockAddr.{ipv4_bits, ipv4_octets, ipv6_octets, unmap_ipv4, is_loopback}`.
  - `CidrRange(Copyable, Equatable, Movable, Send, Sync, TrivialRegisterPassable, Writable)`
    with strict `CidrRange.parse`, `.contains(addr, unmap_v4_mapped=True)`,
    `.contains_ipv4`, `.contains_ipv6`, `.prefix_len`, `.is_ipv4`, `.is_ipv6`
    (`alloc_spy == 0`, default-unmapping `::ffff:a.b.c.d`).
- **Compiler-Barriered Security Hygiene (`perno.spi`, zero crypto algorithms)**:
  - `constant_time_eq(a, b) -> Bool` and `secure_zero(buf)` guarded by volatile
    inline-assembly memory barriers (`alloc_spy == 0`).
- **Observability & Per-Shard Telemetry Enablers (`perno.introspect`, `perno.io`)**:
  - `HdrLatencyHistogram.{sum_ns, count_le_ns}` for Prometheus `_sum` and cumulative
    `le` bucket export (`alloc_spy == 0`), plus `Send, Sync` on `HdrLatencyHistogram`,
    `ProactorStatsSnapshot`, and `ShardMetricsSnapshot`.
  - Defaulted `Io.io_shard_id(self) -> Int` across `Io`, `ProactorIo`, `FiberIo`, and
    `AnyIo` (zero `AnyIo` vtable growth).
- **Packaging & Versioning**:
  - Lockstep `0.2.0` version across `perno`, `perno_compute`, and `perno_gpu` (`pixi.toml`,
    `conda.recipe/recipe.yaml`, `perno/_compat/__init__.mojo`).

### Migration Notes (`0.1.0 -> 0.2.0`)

- No breaking API changes: all `0.1.0` Tier-1 `perno` and Tier-2 `perno.spi` imports
  compile unchanged.
- Precompiled `.mojoc` artifacts remain exact-pinned to `mojo-compiler ==1.3.0.dev2026120805`.

## [0.1.0] - 2026-12-09

- Initial public release of Perno thread-per-core async I/O runtime, `SimProactor` DST,
  zero-copy `perno.bytes`, `perno.service`, `perno.resilience`, `perno.introspect`,
  `perno.spi` (`AnyIo`, `ShardedTcpListener`), and optional `perno_compute` / `perno_gpu`
  sibling packages.
