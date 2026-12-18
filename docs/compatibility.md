# Compatibility, Stability Tiers & Packaging Policy

> **Related Guides:** [README](../README.md) · [Getting Started](getting-started.md) · [Benchmarks](benchmarks.md) · [Memory, Packaging & GPU](memory-packaging-and-gpu.md) · [Contributing](../CONTRIBUTING.md) · [Security](../SECURITY.md)

This document specifies Perno's Mojo toolchain compatibility rules, `.mojoc` binary
packaging policy, three-tier API stability contract (`Gap 13.8`), and recommended
downstream consumption workflows (GitHub repository dependency via
`pixi-build-mojo`, plus precompiled `.mojoc`, `uv`, and local `rattler-build`).

Perno is a **fast, safe, and robust pure-Mojo async runtime** built as a foundation
for TLS, HTTP, web frameworks, RPC services, and network/data systems on top.
Standalone [`perno_compute/`](../perno_compute/README.md) (compute DAG pipelines &
numeric SIMD) and optional deferred [`perno_gpu/`](../perno_gpu/README.md) (MAX GPU
bridge) are separate Option-A sibling packages.

---

## 1. Supported Platforms & Mojo Toolchain Matrix

Perno targets **Unix platforms natively** across macOS Apple Silicon and Linux (`x86_64` & `aarch64`), continuously verified in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) across 9 strict push/PR jobs (native macOS `kqueue`, live Linux `x86_64` & `ARM64` `io_uring`, Docker seccomp `LD-3` `epoll` conformance & `.mojoc` fallback, macOS & Linux ASan/UBSan/TSan sanitizers, and 3-way `rattler-build` `.conda` packaging) plus 2 weekly/dispatch jobs (`-O3 -D ASSERT=all` soak and `tested-mojo-version.txt` artifact publication):

| Platform | Architecture | Default Proactor | Minimum OS / Kernel | CI Status |
| :--- | :--- | :--- | :--- | :---: |
| **macOS** | Apple Silicon (`arm64`) | `KqueueProactor` | macOS Sequoia 15+ | Tier-1 Native CI (`macos-15`) |
| **Linux** | `x86_64` (`x86-64-v3`) | `IoUringProactor` *(opt-in `EpollProactor` via `LD-3`)* | Linux 5.15+ / glibc 2.34+ (Ubuntu 24.04+) | Tier-1 Native CI (`ubuntu-24.04`, live `io_uring` + Docker seccomp `epoll`) |
| **Linux** | `aarch64` (Neoverse N1+) | `IoUringProactor` *(opt-in `EpollProactor` via `LD-3`)* | Linux 5.15+ / glibc 2.34+ (Ubuntu 24.04+) | Tier-1 Native CI (`ubuntu-24.04-arm`, live `io_uring`) |

### Mojo ABI & `.mojoc` Exact-Pin Policy

- **Pinned Mojo version**: `mojo == 1.3.0` (`mojo-compiler == 1.3.0`, tracked centrally in [`perno/_compat/__init__.mojo`](../perno/_compat/__init__.mojo)).
- **`.mojoc` binary compatibility**: Mojo's precompiled `.mojoc` archive format preserves
  non-elaborated Mojo IR and **requires an exact `mojo-compiler` version match** between
  package build and consumer execution.
  - Downstream Pixi projects consuming Perno via `pixi-build-mojo` automatically build
    `perno.mojoc` against the exact `mojo-compiler` resolved in their environment.
  - The local Conda recipe ([`conda.recipe/recipe.yaml`](../conda.recipe/recipe.yaml)) enforces
    `- ${{ pin_compatible('mojo-compiler', exact=true) }}` in `requirements.run`.
  - When consuming Perno across different Mojo compiler builds without matching Conda
    packages, compile directly from source (`-I /path/to/perno` or `mojo precompile`)
    against your local `mojo-compiler`.
- **Compiler compatibility isolation (`perno._compat`)**: Version-sensitive Mojo
  compiler/stdlib internals (`downcast`, `rebind_var`, `forget_deinit`,
  `optimization_level`, `sanitize_address`, and `TESTED_MOJO_MIN_VERSION` /
  `TESTED_MOJO_SNAPSHOT`) are centralized in `perno._compat` so Mojo compiler upgrades
  touch one isolated compatibility shim. Weekly scheduled CI re-validates the pinned Mojo
  toolchain and publishes a `tested-mojo-version.txt` artifact (`tested-mojo-version` job
  in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml)).

---

## 2. Three-Tier API Stability Contract (`Gap 13.8`)

Perno partitions its API surface into three explicit stability tiers plus an internal
compatibility module:

| Tier | Import Path | Audience & Scope | Stability Commitment (`0.x` → `1.0`) |
| :---: | :--- | :--- | :--- |
| **Tier 1** | `perno` *(prelude)* + core opt-in submodules (`perno.bytes`, `perno.service`, `perno.resilience`, `perno.introspect`) | Strictly allowlisted top-level application prelude (**53** symbols enforced by `pixi run test-prelude`): `run`, `sim_run`, `SimRunResult`, `Runtime`, `RuntimeConfig`, `RuntimeHandle`, `ComputePool`, `TaskPriority`, `FiberIo`, `IoGroup`, `ScopedIoGroup`, `TaskTracker`, `TcpListener`/`TcpStream`/`RecvStream`, `UnixListener`/`UnixStream`, `UdpSocket`, `File`/`OpenOptions`, `Command`/`Child`/`AsyncPipe`/`Stdio`/`async_stdin`/`async_stdout`/`async_stderr`, `Closing*` guards, `SockAddr`, `Duration`, `Interval`/`MissedTickBehavior`, `IoError`/`IoErrorContext`, `StopSource`/`StopToken`/`TimeoutStopGuard`, `LocalRc`, and fiber-native sync primitives (`AsyncMutex`/`AsyncRwLock`/`AsyncSemaphore`/`Notify`/`Watch`/`Broadcast`/`BoundedChannel`/`OneshotChannel`/`oneshot_channel`). Core opt-in submodules export zero-copy buffers & SIMD byte scanners (`perno.bytes`: `Bytes`, `BytesMut`, `BytesBatch`, `BytesSlabPool`, `BufChain`, `validate_utf8`, `find_crlf_crlf`, ...), middleware (`perno.service`: `Service`, `Layer`, `MakeService`, `ServiceBuilder`), resilience (`perno.resilience`), and metrics (`perno.introspect`). | Breaking changes require deprecation notes and migration guidance; core signatures stabilize first for `1.0`. |
| **Tier 2** | `perno.spi` | Systems Programming Interface: 16B `AnyIo`, `ShardedTcpListener`/`ShardTcpAcceptor*`/`ClosingShardTcpAcceptor`, `SpinLock`, `Send`/`Sync`, `SendList`/`SendResult`/`is_structurally_send`, `fill_random`/`random_u64`/`constant_time_eq`/`secure_zero`/`cpu_relax`, `DrainOutcome`/`RuntimePhase`, `SplittableStream`, `AsyncClose`, `AsyncRead`/`AsyncWrite`/`AsyncBufRead`/`AsyncWriteVectored`, `BufReader`/`BufWriter`/`MemStream`, `CidrRange`, `AsyncDnsResolver`/`resolve_host*`/`connect_host`, `FileMetadata`/`canonicalize`/`sendfile_to`/`remove_file_at`/`remove_dir_at`/`ClosingTempFile`/`TempFileHandle`, `O_DIRECTORY`/`O_EXCL`/`O_NOFOLLOW`/`AT_REMOVEDIR`/`POLLIN`/`POLLOUT`/`FIBER_STACK_*`, `CoreShard`, `Proactor`, `DefaultProactor`, `SimProactor`, `NoopProactor`, `IntrusiveOpHeader`, `WorkerHandle`, `SlabAllocator`, `StatsSlabAllocator`, `TimingWheel`, `CalibratedClock`, `WallClock`, `IoBuffer`, `IoBufferDomain`, `TickPollHook`, `DoorbellHandle`, `ShardWaker`, `StackPool`, `FiberExecutor`, `ComputeCtx`, `DisjointSpan`, `join_recurse`, `split_disjoint_mut`, `SpawnBlockingSender`/`AsyncComputeSender`, `MakeService`/`SharedMakeService`/`LayeredMakeService`/`Service`/`Layer`/`StackLayer`, Layer-0 `Sender`/`Receiver`/`OperationState`/`ComposableSender`/`SenderAdaptor`/`Just`/`Then`/`then`/`let_value`/`when_all`/`pipe`/`group`/`with_timeout`/`with_stop_token`, and linear `BufLease`/`InFlightOp`. | ABI-locked within a minor release (`0.x`); may evolve across minor releases to track kernel/Mojo advances. |
| **Tier 3** | `perno.experimental` | Evolving diagnostics & kernel previews: `FiberSnapshot`, `dump_executor_fibers`, `UringTier`, `LinuxProactorKind`, `probe_linux_proactor_kind`, `asan_fiber_hooks_enabled`, `guard_registry_active_count`, `use_asm_oracle`, `save_fp_ctrl`, plus optional standalone `perno_gpu` MAX device hooks (deferred last-layer extension). | May change between minor releases while graduating to Tier 1 or Tier 2. |
| **Internal** | `perno._compat` | Isolated Mojo `1.3.0` compiler/stdlib compatibility shim (`TESTED_MOJO_MIN_VERSION`, `TESTED_MOJO_SNAPSHOT`). | Private to Perno; not part of the public compatibility contract. |

> **Tier-1 Allowlist Gate (`pixi run test-prelude`)**: CI strictly enforces that
> `perno/__init__.mojo` exports only the curated Tier-1 application prelude (`<= 55`
> symbols, currently **53**) and does not leak Tier-2/SPI primitives (`CoreShard`,
> `FiberExecutor`, `SimProactor`, `SlabAllocator`, `split_disjoint_mut`, `Just`, `Then`,
> etc.), which live in `perno.spi`.

---

## 3. Standalone Option-A Packages & Licensing Boundary (`LD-6`)

| Package | Path | License | Scope & Dependencies |
| :--- | :--- | :--- | :--- |
| **`perno`** (core) | `perno/` | **Apache-2.0** | **Primary async runtime**: Pure Mojo stdlib + OS syscalls (**0** `max` imports, **0** `std.python` imports) |
| **`perno-compute`** *(optional Option-A compute)* | [`perno_compute/`](../perno_compute/README.md) | **Apache-2.0** | Register-fused numeric `perno_compute.simd`, compute DAG `perno_compute.pipeline`, and DAG `perno_compute.introspect` built over `perno` |
| **`perno-gpu`** *(experimental, deferred last layer)* | [`perno_gpu/`](../perno_gpu/README.md) | **Apache-2.0** *(MAX runtime subject to MAX License when enabled)* | Lower-priority optional extension over `perno`; Modular MAX GPU device hooks gated behind `-D PERNO_GPU_ENABLE_MAX_DEVICE=1` |

---

## 4. Downstream Consumption Workflows

### A. Pixi GitHub Repository Dependency via `pixi-build-mojo` *(Primary / Recommended)*

Perno's root [`pixi.toml`](../pixi.toml) configures `[workspace] preview = ["pixi-build"]` and the
`pixi-build-mojo` backend (`>=0.2.10,<1`, available directly from `conda-forge` on `osx-arm64`,
`linux-64`, and `linux-aarch64` with no extra third-party channels required). Downstream Pixi
projects can depend on Perno directly from GitHub or a local checkout:

```toml
[workspace]
name = "my-app"
version = "0.2.0"
channels = ["https://conda.modular.com/max/", "conda-forge"]
platforms = ["osx-arm64", "linux-64", "linux-aarch64"]
preview = ["pixi-build"]

[dependencies]
mojo = "==1.3.0"
perno = { git = "https://github.com/IbarraSamuel/perno", tag = "v1.3.0" }
# Optional compute DAG & fused numeric SIMD sibling package:
# perno-compute = { git = "https://github.com/IbarraSamuel/perno", tag = "v1.3.0", subdirectory = "perno_compute" }
# Or for a local checkout:
# perno = { path = "/path/to/perno" }
```

Install, run, and build with **zero `-I` source flags** — `pixi-build-mojo` builds
`lib/mojo/perno.mojoc` via `mojo precompile --Werror` and pins the consumer's exact
`mojo-compiler` automatically:

```bash
pixi install
pixi run mojo run --Werror main.mojo
pixi run mojo build --Werror -O3 main.mojo -o my-app
```

Verify the end-to-end external consumer workflow locally from the Perno repository via
`pixi run test-pixi-build`.

### B. Manual Precompiled `.mojoc` or `uv` PyPI Wheel Workflow

When consuming Perno without `pixi-build` (for example from a local `.mojoc` build or a `uv`
virtual environment using PyPI):

```bash
# Option 1: Precompile from a local checkout with Pixi
pixi run build-package          # -> package/perno.mojoc
pixi run build-compute-package  # -> package/perno_compute.mojoc
pixi run mojo run -I /path/to/perno/package app.mojo
pixi run mojo build -O3 -I /path/to/perno/package app.mojo -o app

# Option 2: Precompile against Mojo 1.3.0 from PyPI in `uv`
uv venv --python 3.12
uv pip install "mojo==1.3.0"

uv run mojo precompile --Werror /path/to/perno/perno -o .mojoc/perno.mojoc
uv run mojo precompile --Werror -I .mojoc /path/to/perno/perno_compute/perno_compute -o .mojoc/perno_compute.mojoc
uv run mojo run -I .mojoc app.mojo
```

*(Optional last-layer `perno_gpu/` can likewise be precompiled locally via `pixi run build-gpu-package` or `mojo precompile --Werror -I .mojoc /path/to/perno/perno_gpu/perno_gpu -o .mojoc/perno_gpu.mojoc` when explicitly needed.)*

### C. Local Conda Package Build (`rattler-build`)

For building local `.conda` archives of core `perno` (and optionally `perno-compute`) with exact `mojo-compiler` pinning and smoke tests:

```bash
pixi exec rattler-build build \
  -c https://conda.modular.com/max -c conda-forge \
  --recipe conda.recipe/recipe.yaml

# Optional standalone `perno-compute` sibling package:
pixi exec rattler-build build \
  -c https://conda.modular.com/max -c conda-forge \
  --recipe perno_compute/conda.recipe/recipe.yaml
```
