# Changelog

All notable changes to Perno are documented in this file.
Perno follows semantic versioning across lockstep `0.x` ecosystem releases (`perno`,
`perno_compute`, `perno_gpu`, `perno-tls`, `perno-http`, `perno-web`).

## [Unreleased]

### Changed

- **Stable Mojo `1.3.0` (`421b1046`) Toolchain Upgrade**:
  - Switched Conda channels to `https://conda.modular.com/max/` and pinned
    `mojo ==1.3.0` / `mojo-compiler ==1.3.0` across `pixi.toml` (including
    `test-pixi-build`), `perno_compute/pixi.toml`, `perno_gpu/pixi.toml`,
    `pixi.lock`, all `conda.recipe/recipe.yaml` files,
    `.github/workflows/ci.yml`, `perno/_compat/__init__.mojo`, and
    documentation.
  - Migrated to stabilized `enum` and `union` keywords across `perno/` and
    `perno_gpu/`, added explicit `MutOpaquePointer` imports from `std.memory`,
    and updated `pop.global_alloc` `Pointer` construction to `kgen_pointer=`.
- **Documentation & Benchmarks**:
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
- **`ReadinessAdapter` `connect_pending` / `EVFILT_READ` Race (`perno/proactor/readiness.mojo`)**:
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
