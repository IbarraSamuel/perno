# Perno

[![CI](https://github.com/IbarraSamuel/perno/actions/workflows/ci.yml/badge.svg)](https://github.com/IbarraSamuel/perno/actions/workflows/ci.yml)
[![Mojo 1.3.0](https://img.shields.io/badge/Mojo-1.3.0-orange)](https://www.modular.com/mojo)
[![Version](https://img.shields.io/badge/Version-1.3.2-informational)](CHANGELOG.md)
[![Platforms](https://img.shields.io/badge/Platforms-macOS%20arm64%20%7C%20Linux%20x86__64%20%7C%20Linux%20arm64-lightgrey)](docs/compatibility.md)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Fast, zero-allocation, thread-per-core async I/O, stackful fibers, deterministic simulation, and parallel compute runtime in pure Mojo.**

Perno is a low-level systems runtime foundation for building TLS transports, HTTP engines, web frameworks, RPC services, and data-intensive servers in pure Mojo 1.3. Looking for TLS, HTTP, or a web framework? See the [Perno Ecosystem](#perno-ecosystem) (`perno-tls`, `perno-http`, `perno-web`).

## Features

- **Native thread-per-core I/O**: `io_uring` on Linux (with explicit opt-in `epoll` fallback) and `kqueue` on macOS Apple Silicon across TCP, UDP, Unix sockets, async DNS, async files, and event-driven subprocesses.
- **Ergonomic stackful fibers & zero-vtable Layer-0 senders**: Write sequential `try`/`with` code with `perno.run` and `IoGroup`, or drop down to zero-allocation P2300 sender pipelines (`|` / `&` / `group`).
- **Compile-time linear safety**: `not Deinitable` resource guards (`Closing*`, `ClosingTempFile`, `BufLease`, `InFlightOp`) and origin tracking turn FD leaks, buffer UAF, and `!Send` races into compile errors.
- **Deterministic simulation testing (DST)**: Run the exact same generic `def proto[I: Io](mut io: I)` code on `SimProactor` via `perno.sim_run` with seeded fault injection, virtual clocks, and leak assertions.
- **Single-runtime parallel compute**: Lock-free Chase-Lev Heartbeat fork-join (`Runtime.compute`, `parallel_for`, `parallel_reduce`, `ComputePool`) co-scheduled on the same P-core shards with zero ambient TLS.
- **Opt-in zero-overhead submodules**: `perno.bytes` (refcounted wire buffers + SIMD UTF-8/CRLF scanners), `perno.service` (shard-aware middleware), `perno.resilience` (`StopToken` retries/timeouts/circuit breakers/rate limiters), and `perno.introspect` (metrics & HDR histograms).

## Installation

Add Perno to your `pixi.toml` via `pixi-build-mojo` (requires exact `mojo == 1.3.0` for `.mojoc` IR compatibility — see [`docs/compatibility.md`](docs/compatibility.md) for `uv` and `rattler-build` guides):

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
```

```bash
pixi install
pixi run mojo run --Werror main.mojo
pixi run mojo build --Werror -O3 main.mojo -o my-app
```

| Optional Sibling Package | Purpose | Docs |
| :--- | :--- | :--- |
| **`perno-compute`** | Single-entry Heartbeat compute DAGs, `comptime_run`, zero-cost tracing, and register-fused numeric SIMD | [`perno_compute/README.md`](perno_compute/README.md) |
| **`perno-gpu`** *(experimental / deferred)* | Optional Modular MAX host-DMA & non-blocking reactor bridge (core `perno` has zero `max` imports) | [`perno_gpu/README.md`](perno_gpu/README.md) |

## Quickstart

A complete async TCP echo server and client using Tier-1 `perno.run`, `[]`-free linear `Closing*` guards, `IoGroup`, and zero-copy `RecvStream.next_scoped`:

```mojo
from perno import FiberIo, IoGroup, SockAddr, TcpListener, TcpStream, run


def main() raises:
    def _echo(mut io: FiberIo[]) raises -> Int:
        with TcpListener.bind(io, SockAddr.localhost(0)).closing(io) as srv:
            var addr = srv.local_addr()
            var grp = IoGroup.for_io(io)
            var echoed = 0

            def _handle(mut sio: FiberIo[]) raises {var srv, mut echoed}:
                with srv.accept(sio).closing(sio) as conn:
                    var stream = conn.recv_stream()
                    while case .some(var chunk) = stream.next_scoped(sio):
                        with chunk^ as data:
                            echoed += conn.send_all(sio, data)

            grp.spawn(io, _handle)

            with TcpStream.connect(io, addr).closing(io) as client:
                _ = client.send_all(io, "hello perno")
                var buf = List[UInt8](length=11, fill=UInt8(0))
                client.recv_exact(io, Span(buf))

            grp^.wait_all_raising(io)
            return echoed

    print("echoed bytes:", run(_echo))
```

For multi-shard `Runtime`, UDP, async files, `AsyncMutex`/`Broadcast`, and `perno.sim_run` DST tutorials, see [`docs/getting-started.md`](docs/getting-started.md).

## Performance Highlights

Measured as raw wall-clock 3-run medians on Apple Silicon M1 (`-O3`, Mojo `1.3.0`, `alloc_spy == 0` verifying zero hot-path heap allocations):

| Workload | Perno (`-O3`, Med) | Reference / Notes |
| :--- | :---: | :--- |
| **Stackful `FiberContext` Switch** | **`7.169 ns`** | Beats C++20 (`8.07 ns`) & Zig (`7.96 ns`); `24.665 ns` spawn+run+recycle |
| **`RigtorpSpsc` 2T Stream (`B=64`)** | **`1,064.6 M/s`** | `0.939 ns/op`, `119.1 ns` 2T cross-core RTT |
| **4-Core Heartbeat Tree-Sum (`16.7M`)** | **`539 QPS` (`4.24×`)** | `1.806 ms` med vs C++20 (`2.48 ms`) & Rust (`2.46–2.50 ms`) |
| **HTTP/1.1 P16 2T (`32c` loopback)** | **`1,950,819 QPS`** | `3.231M` peak, `168 B/conn`, beats C++20 `kevent64` (`1.31–1.35M QPS`) |
| **Layer-0 `OpState` Static / Dynamic** | **`0.414 ns` / `2.359 ns`** | `128 B` pinned state, zero vtables, `0` allocs |

See [`docs/benchmarks.md`](docs/benchmarks.md) for the full 13-row benchmark matrix, footprint gates, methodology, and reproduction commands.

## Perno Ecosystem

```mermaid
flowchart BT
    perno["perno (Async I/O, Fibers, DST, Compute)"]
    tls["perno-tls (OpenSSL 3.x TLS 1.2/1.3)"]
    http["perno-http (HTTP/1.1 & HTTP/2 Engine)"]
    web["perno-web (Web Framework)"]

    perno --> tls
    perno --> http
    tls --> http
    http --> web
    tls --> web
    perno --> web

    compute["perno-compute (opt-in)"] -.-> perno
    compress["perno-compress (opt-in)"] -.-> http
    ws["perno-ws (opt-in)"] -.-> http
    mojn["perno-web-mojn (opt-in)"] -.-> web
```

| Package | Layer | Use When You Need | Optional Siblings |
| :--- | :--- | :--- | :--- |
| [**`perno`**](https://github.com/IbarraSamuel/perno) ***(this repo)*** | Async Runtime | Thread-per-core `io_uring`/`kqueue`/`epoll`, stackful fibers, DST (`SimProactor`), sync primitives | [`perno-compute`](perno_compute/README.md), [`perno-gpu`](perno_gpu/README.md) |
| [**`perno-tls`**](https://github.com/IbarraSamuel/perno-tls) | Transport Security | Zero-alloc OpenSSL 3.x TLS 1.2/1.3, mTLS, ALPN, SNI hot reload, `MaybeTlsStream` | — |
| [**`perno-http`**](https://github.com/IbarraSamuel/perno-http) | Protocol Engine | Raw HTTP/1.1 & HTTP/2 multi-shard server, pooled client, Sans-I/O SIMD codecs | [`perno-compress`](https://github.com/IbarraSamuel/perno-http/tree/main/perno_compress), [`perno-ws`](https://github.com/IbarraSamuel/perno-http/tree/main/perno_ws) |
| [**`perno-web`**](https://github.com/IbarraSamuel/perno-web) | Web Framework | Radix routing, typed extractors, middleware, JSON, WS/SSE, OpenAPI 3.1, auth, metrics | [`perno-web-mojn`](https://github.com/IbarraSamuel/perno-web/tree/main/perno_web_mojn) |

## API Stability

- **Tier 1 (`perno` + `perno.{bytes,service,resilience,introspect}`)**: Curated 53-symbol application prelude (CI-enforced `<= 55`) and opt-in core submodules; stabilizes first for `1.0`.
- **Tier 2 (`perno.spi`)**: Systems Programming Interface (`AnyIo`, `ShardedTcpListener`, `CoreShard`, `FiberExecutor`, `Proactor`, `SlabAllocator`, `TimingWheel`, Layer-0 senders, linear `BufLease`/`InFlightOp`, `AsyncDnsResolver`, `CidrRange`, `ClosingTempFile`).
- **Tier 3 (`perno.experimental`)**: Evolving diagnostics and kernel-feature previews. Full contract and platform matrix: [`docs/compatibility.md`](docs/compatibility.md).

## Documentation & Examples

| Guide | Covers |
| :--- | :--- |
| **[Getting Started](docs/getting-started.md)** | Layer-1 tutorial: `perno.run`, `Runtime`, TCP/UDP/File I/O, sync primitives, and `sim_run` |
| **[Troubleshooting](docs/troubleshooting.md)** | Compiler-error cookbook mapped to Perno's 37 linear, origin, and `Send` compile-fail guards |
| **[Fibers, Resilience & DST](docs/fibers-resilience-and-dst.md)** | Stackful fibers, `Io`/`AnyIo`, `IoGroup`, `perno.resilience`, and fault-injected `SimProactor`/`SimWorld` |
| **[Layer-0 P2300 & Linear Safety](docs/layer0-p2300-and-linear-safety.md)** | Zero-vtable senders, `\|`/`&`/`group` algebra, `IntrusiveOpHeader`, and linear `BufLease`/`InFlightOp` |
| **[Compute Pipelines & SIMD](docs/compute-pipelines-and-simd.md)** | Heartbeat fork-join, `ComputePool`, and `perno_compute.{pipeline,introspect,simd}` |
| **[Memory, Packaging & GPU](docs/memory-packaging-and-gpu.md)** | Hybrid `SlabAllocator`, `TimingWheel`, cross-platform proactors, `.mojoc` packaging, and `perno_gpu` |
| **[Benchmarks](docs/benchmarks.md)** | Full Apple M1 `-O3` results, `alloc_spy == 0` methodology, footprint gates, and repro commands |
| **[Compatibility & Packaging](docs/compatibility.md)** | Supported platforms, Mojo `1.3.0` `.mojoc` exact-pin policy, stability tiers, and `uv`/`rattler-build` guides |
| **[Architecture (`DESIGN.md`)](DESIGN.md)** | Living architecture specification, acyclic DAG, and ABI tables |
| **[Changelog](CHANGELOG.md)** · **[Contributing](CONTRIBUTING.md)** | Release history, local test/sanitizer/benchmark matrix, and CI workflow |

Run any example from a repo checkout with `pixi run mojo run --Werror -I . examples/<name>.mojo` (add `-I perno_compute` for compute examples, or `-I perno_compute -I perno_gpu` for `ai_sse_gateway.mojo`):

| Example | Demonstrates |
| :--- | :--- |
| [`examples/tcp_echo.mojo`](examples/tcp_echo.mojo) | Multi-shard TCP echo (`start_serving_all_shards`, `IoGroup`, `Closing*`, graceful `drain`) |
| [`examples/http_server.mojo`](examples/http_server.mojo) | Concurrent multi-shard HTTP/1.1 server (`BytesMut`, SIMD `find_crlf_crlf`, `LocalRc`, `MakeService`) |
| [`examples/rpc_timeout_cancel.mojo`](examples/rpc_timeout_cancel.mojo) | Client/server RPC with `TimeoutStopGuard`, `WithStopToken`, and `accept_resilient` |
| [`examples/async_fanout_race.mojo`](examples/async_fanout_race.mojo) | Scatter-gather fan-out, hedged racing (`io_select`), and Layer-0 P2300 `CoreShard.block_on` |
| [`examples/udp_and_fs.mojo`](examples/udp_and_fs.mojo) | Proactor UDP ping-pong and TOCTOU-free dirfd async file I/O (`ClosingTempFile`, `canonicalize`) |
| [`examples/dst_protocol_test.mojo`](examples/dst_protocol_test.mojo) | Single generic protocol tested live and across 20 fault-injected `SimProactor` seeds via `sim_run` |
| [`examples/parallel_quicksort.mojo`](examples/parallel_quicksort.mojo) | Multi-core Heartbeat quicksort (`DisjointSpan`, `join_recurse`, `parallel_reduce`, `oneshot_channel`) |
| [`examples/parallel_analytics.mojo`](examples/parallel_analytics.mojo) | Parallel `parallel_for_chunks`, single-pass reductions, and batched `CoreSpscChannel` streaming |
| [`examples/ergonomic_pipelines.mojo`](examples/ergonomic_pipelines.mojo) | `perno_compute` DAGs, `comptime_run`, Mermaid/tracing, fused SIMD, and `perno.resilience` DST |
| [`examples/ai_sse_gateway.mojo`](examples/ai_sse_gateway.mojo) | Optional `perno_gpu` + `perno_compute` streaming SSE gateway with `DynamicBatcher` |

## Development

```bash
pixi run test-all    # Unit, integration, examples, DST, compile-fail, cross, docs, prelude & .mojoc
pixi run test-docs   # Compile README.md, docs/*.md, perno_compute/README.md & examples/*.mojo
pixi run format      # Format all Mojo sources
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the full 40+ suite test, ASan/TSan sanitizer, benchmark, and `rattler-build` matrix.

## License

- Core `perno` and `perno-compute` are licensed under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE)).
- Optional `perno-gpu` integration sources are Apache-2.0; optional use with Modular's **MAX SDK** remains subject to the MAX License for Modular MAX components.
- For vulnerability reporting and security policy, see [`SECURITY.md`](SECURITY.md).
