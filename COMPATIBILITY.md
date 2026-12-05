# Compatibility, Stability Tiers & Packaging Policy

This document specifies Perno's Mojo toolchain compatibility rules, `.mojoc` binary
packaging policy, three-tier API stability contract (`Gap 13.8`), and recommended
downstream consumption workflows (`pixi`, `uv`, `rattler-build`, and `modular-community`).

---

## 1. Supported Platforms & Mojo Toolchain Matrix

Perno targets **Unix platforms natively** (Windows is supported via WSL2 on Linux):

| Platform | Architecture | Default Proactor | Minimum OS / Kernel | Status |
| :--- | :--- | :--- | :--- | :---: |
| **macOS** | Apple Silicon (`arm64`) | `KqueueProactor` | macOS Sequoia 15+ | Tier-1 Native CI (`macos-15`) |
| **Linux** | `x86_64` (`x86-64-v3`) | `IoUringProactor` *(opt-in `EpollProactor`)* | Linux 5.15+ / glibc 2.34+ (Ubuntu 24.04+) | Tier-1 Native CI (`ubuntu-24.04`) |
| **Linux** | `aarch64` (Neoverse N1+) | `IoUringProactor` *(opt-in `EpollProactor`)* | Linux 5.15+ / glibc 2.34+ (Ubuntu 24.04+) | Tier-1 Native CI (`ubuntu-24.04-arm`) |

### Mojo Nightly ABI & `.mojoc` Exact-Pin Policy

- **Minimum Mojo version**: `mojo >= 1.3.0.dev0` (tracked centrally in [`perno/_compat/__init__.mojo`](perno/_compat/__init__.mojo)).
- **`.mojoc` binary compatibility**: Mojo's precompiled `.mojoc` archive format preserves
  non-elaborated Mojo IR and **requires an exact `mojo-compiler` version match** between
  package build and consumer execution.
  - Every Conda recipe (`conda.recipe/recipe.yaml` and `perno_gpu/conda.recipe/recipe.yaml`)
    enforces `- ${{ pin_compatible('mojo-compiler', exact=true) }}` in `requirements.run`.
  - When consuming Perno across different nightly snapshots without matching Conda builds,
    compile directly from source (`-I /path/to/perno` or `mojo precompile`) against your
    local `mojo-compiler`.
- **Nightly isolation (`perno._compat`)**: Volatile Mojo nightly compiler/stdlib internals
  (`downcast`, `rebind_var`, `forget_deinit`, `OptimizationLevel`, `SanitizeAddress`, and
  `TESTED_MOJO_MIN_VERSION` / `TESTED_MOJO_SNAPSHOT`) are centralized in `perno._compat`
  so nightly upgrades touch one isolated compatibility shim. Weekly scheduled CI validates
  fresh nightlies automatically.

---

## 2. Three-Tier API Stability Contract (`Gap 13.8`)

Perno partitions its API surface into three explicit stability tiers plus an internal
compatibility module:

| Tier | Import Path | Audience & Scope | Stability Commitment (`0.x` → `1.0`) |
| :---: | :--- | :--- | :--- |
| **Tier 1** | `perno` | Application prelude: `perno.run`, `perno.sim_run`, `SimRunResult`, `Runtime`, `RuntimeConfig`, `ComputePool`, `FiberIo`, `IoGroup`, `ScopedIoGroup`, `TcpListener`/`TcpStream`/`UdpSocket`/`File`, `Duration`, `Interval`, `IoError`, `StopSource`/`StopToken`, `Bytes`/`BytesMut`/`BufChain`, `Service`/`Layer`, `AsyncMutex`/`AsyncSemaphore`/`Notify`/`Watch`/`BoundedChannel`/`OneshotChannel`, plus opt-in submodules (`perno.pipeline`, `perno.simd`, `perno.resilience`, `perno.bytes`, `perno.service`). | Breaking changes require deprecation notes and migration guidance; core signatures stabilize first for `1.0`. |
| **Tier 2** | `perno.spi` | Systems Programming Interface: `CoreShard`, `Proactor`, `IntrusiveOpHeader`, `WorkerHandle`, `SlabAllocator`, `StatsSlabAllocator`, `TimingWheel`, `IoBuffer`, `IoBufferDomain`, `TickPollHook`, `DoorbellHandle`, `ShardWaker`, `StackPool`, `FiberExecutor`, Layer-0 `Sender`/`Receiver`/`OperationState`, and linear `BufLease`/`InFlightOp`. | ABI-locked within a minor release (`0.x`); may evolve across minor releases to track kernel/Mojo advances. |
| **Tier 3** | `perno.experimental` | Evolving diagnostics & kernel previews: `FiberSnapshot`, `dump_executor_fibers`, `UringTier`, `LinuxProactorKind`, `probe_linux_proactor_kind`, `asan_fiber_hooks_enabled`, `guard_registry_active_count`, `use_asm_oracle`, `save_fp_ctrl`, plus standalone `perno_gpu` MAX device hooks & `perno_py`. | May change between minor releases while graduating to Tier 1 or Tier 2. |
| **Internal** | `perno._compat` | Mojo nightly compiler/stdlib compatibility shim (`TESTED_MOJO_MIN_VERSION`, `TESTED_MOJO_SNAPSHOT`). | Private to Perno; not part of the public compatibility contract. |

> **0.1.x Backwards Compatibility Note**: Legacy Tier-2 symbols historically imported from
> top-level `perno` remain re-exported in `perno/__init__.mojo` throughout `0.1.x` so
> existing consumers never break; new systems integrations should import them from `perno.spi`.

---

## 3. Standalone Option-A Packages & Licensing Boundary (`LD-6`)

| Package | Path | License | Dependencies |
| :--- | :--- | :--- | :--- |
| **`perno`** (core) | `perno/` | **Apache-2.0** | Pure Mojo stdlib + OS syscalls (**0** `max` imports, **0** `std.python` imports) |
| **`perno_gpu`** | `perno_gpu/` | **Apache-2.0** *(MAX runtime subject to MAX License when enabled)* | `perno`; optional Modular MAX GPU device hooks gated behind `-D PERNO_GPU_ENABLE_MAX_DEVICE=1` |
| **`perno_py`** | `perno_py/` | **Apache-2.0** | `perno` + Python / `std.python` (`PythonModuleBuilder` + `GILReleased`) |

---

## 4. Downstream Consumption Workflows

### A. Pixi (`conda-forge` + Modular Nightly Channel)

Add Modular's nightly channel in your project's `pixi.toml`:

```toml
[workspace]
channels = ["https://conda.modular.com/max-nightly", "conda-forge"]
platforms = ["osx-arm64", "linux-64", "linux-aarch64"]

[dependencies]
mojo = ">=1.3.0.dev0"
```

Consume Perno from a precompiled `.mojoc` directory or local checkout:

```bash
# Build precompiled archives
pixi run build-package        # -> package/perno.mojoc
pixi run build-gpu-package    # -> package/perno_gpu.mojoc

# Compile/run downstream app against `.mojoc` only (zero raw `.mojo` sources needed)
pixi run mojo run -I /path/to/perno/package app.mojo
pixi run mojo build -O3 -I /path/to/perno/package app.mojo -o app
```

### B. `uv` / Python Wheel Workflow (Source + `mojo precompile`)

When managing Modular's nightly Mojo toolchain in a `uv` virtual environment:

```bash
uv venv --python 3.12
uv pip install --prerelease=allow \
  --extra-index-url https://whl.modular.com/nightly/simple/ \
  mojo

# Precompile Perno once for your installed nightly wheel
uv run mojo precompile --Werror /path/to/perno/perno -o .mojoc/perno.mojoc
uv run mojo precompile --Werror -I .mojoc /path/to/perno/perno_gpu/perno_gpu -o .mojoc/perno_gpu.mojoc

# Run or build your application
uv run mojo run -I .mojoc app.mojo
```

### C. Conda / `rattler-build` & `modular-community` (`prefix.dev`)

Both `perno` and `perno-gpu` ship standard `rattler-build` recipes with exact `mojo-compiler`
pinning and smoke tests:

```bash
# Build core `perno` conda package
pixi exec rattler-build build \
  -c https://conda.modular.com/max-nightly -c conda-forge \
  --recipe conda.recipe/recipe.yaml

# Build standalone `perno-gpu` conda package
pixi exec rattler-build build \
  -c https://conda.modular.com/max-nightly -c conda-forge \
  --recipe perno_gpu/conda.recipe/recipe.yaml
```

For `pixi-build-mojo` / `modular-community` (`prefix.dev`) publishing, replace the local
`source: path:` entry with a tagged `git:` URL and 40-character `rev:` commit SHA.
