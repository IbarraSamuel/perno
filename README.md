# Perno

[![CI](https://github.com/IbarraSamuel/perno/actions/workflows/ci.yml/badge.svg)](https://github.com/IbarraSamuel/perno/actions/workflows/ci.yml)
[![Mojo 1.3.0](https://img.shields.io/badge/Mojo-1.3.0-orange)](https://www.modular.com/mojo)
[![Version](https://img.shields.io/badge/Version-1.3.2-informational)](CHANGELOG.md)
[![Platforms](https://img.shields.io/badge/Platforms-macOS%20arm64%20%7C%20Linux%20x86__64%20%7C%20Linux%20arm64-lightgrey)](docs/compatibility.md)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**A fast, thread-per-core async I/O and parallel compute runtime in pure Mojo.**

Perno is the foundation for building network services, RPC servers, protocol engines, and data-intensive apps in Mojo 1.3 with predictable low latency and no hidden heap allocations. If you want TLS, HTTP, or a web framework out of the box, start higher up in the [Perno Ecosystem](#the-perno-ecosystem).

## Why Perno

- **Native async I/O everywhere:** Built directly on `io_uring` on Linux (with an opt-in `epoll` fallback) and `kqueue` on macOS Apple Silicon for TCP, UDP, Unix sockets, DNS, files, and subprocesses.
- **Easy to write, fast to run:** Write straightforward sequential code with lightweight stackful fibers and `with` blocks, or drop down to low-level composable async pipelines when you need maximum control.
- **Bugs caught before your app runs:** Resource guards and ownership checks catch leaked file descriptors, dangling buffers, and unsafe cross-thread sharing at compile time.
- **Testable without flakiness:** Run the exact same networking code under a deterministic simulator with virtual clocks and repeatable fault injection.
- **I/O and compute under one roof:** Spread CPU-heavy work across the same worker cores with built-in parallel loops, reductions, and fork-join tasks.

## Installation

Add Perno to your `pixi.toml` from [Mojo Forge](https://prefix.dev/mojo-forge):

```toml
[workspace]
name = "my-app"
version = "0.2.0"
channels = ["https://prefix.dev/max", "https://prefix.dev/mojo-forge", "https://prefix.dev/conda-forge"]
platforms = ["osx-arm64", "linux-64", "linux-aarch64"]

[dependencies]
mojo = "==1.3.0"
perno = ">=1.3.2,<1.4"
```

```bash
pixi install
pixi run mojo run --Werror main.mojo
pixi run mojo build --Werror -O3 main.mojo -o my-app
```

Supports macOS Apple Silicon and Linux (`x86_64` and `arm64`). Because precompiled Mojo archives require an exact compiler match, keep `mojo = "==1.3.0"` — see [Compatibility & Packaging](docs/compatibility.md) for details and alternative workflows.

Need compute pipelines or GPU integration? Perno also ships two optional sibling packages in this repo: [`perno-compute`](perno_compute/README.md) (DAG pipelines and fused numeric SIMD) and [`perno-gpu`](perno_gpu/README.md) (experimental Modular MAX bridge).

## Quickstart

Here is a complete async TCP echo server and client using `perno.run`, structured concurrency with `IoGroup`, and scoped `.closing(io)` guards so sockets always close cleanly:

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

Next up: [Getting Started](docs/getting-started.md) walks through multi-shard servers, UDP, async files, channels, and deterministic simulation tests.

## Performance at a Glance

Measured on Apple Silicon M1 (`-O3`, Mojo `1.3.0`, with zero steady-state heap allocations on hot paths):

- **Fiber context switch:** `7.169 ns` median (faster than C++20 at `8.07 ns` and Zig at `7.96 ns`).
- **4-core parallel tree-sum (16.7M items):** `1.806 ms` median (`4.24×` scaling, ahead of C++20 at `2.48 ms` and Rust at `2.46–2.50 ms`).
- **Cross-core SPSC channel:** over `1,064 M` ops/sec (`0.939 ns/op`).
- **HTTP/1.1 loopback (2 threads):** `1.95M QPS` median (`3.23M` peak, `168 B` per connection).

See [Benchmarks](docs/benchmarks.md) for the full 13-workload comparison, methodology, and commands to reproduce these numbers.

## The Perno Ecosystem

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

| Package | Role | Best For |
| :--- | :--- | :--- |
| [**`perno`**](https://github.com/IbarraSamuel/perno) *(this repo)* | Async runtime | Custom network servers, RPC engines, deterministic testing, and parallel compute |
| [**`perno-tls`**](https://github.com/IbarraSamuel/perno-tls) | Transport security | Adding TLS 1.2/1.3, mTLS, ALPN, and hot certificate reloads to TCP streams |
| [**`perno-http`**](https://github.com/IbarraSamuel/perno-http) | Protocol engine | High-speed HTTP/1.1 and HTTP/2 servers, pooled clients, and raw protocol codecs |
| [**`perno-web`**](https://github.com/IbarraSamuel/perno-web) | Web framework | REST APIs, routing, typed extractors, middleware, WebSockets, SSE, and auth |

## Documentation & Resources

Perno separates its public API into a small, stable application prelude (`perno`), a systems interface for library authors (`perno.spi`), and an experimental area (`perno.experimental`). See [Compatibility & Packaging](docs/compatibility.md) for the full stability contract.

- **Guides**
  - [Getting Started](docs/getting-started.md) — Step-by-step tour of fibers, multi-shard runtimes, networking, files, sync primitives, and simulation tests.
  - [Troubleshooting](docs/troubleshooting.md) — Friendly cookbook for fixing common compile-time safety errors.
  - [Examples](examples/README.md) — 10 runnable programs covering TCP, HTTP/1.1, RPC timeouts, UDP, async files, parallel compute, and more.
- **Deep Dives**
  - [Fibers, Resilience & DST](docs/fibers-resilience-and-dst.md) — Stackful fibers, retries, timeouts, circuit breakers, and deterministic simulation.
  - [Layer-0 Pipelines & Linear Safety](docs/layer0-p2300-and-linear-safety.md) — Low-level composable async pipelines and compile-time resource safety.
  - [Compute Pipelines & SIMD](docs/compute-pipelines-and-simd.md) — Fork-join parallelism and `perno-compute` DAGs and numeric SIMD.
  - [Memory, Packaging & GPU](docs/memory-packaging-and-gpu.md) — Allocators, timers, OS proactors, packaging, and `perno-gpu`.
  - [Benchmarks](docs/benchmarks.md) — Full benchmark results, memory footprint notes, and reproduction commands.
  - [Compatibility & Packaging](docs/compatibility.md) — Supported platforms, Mojo version pinning, and install/build recipes.
- **Optional Sibling Packages**
  - [`perno-compute`](perno_compute/README.md) — Parallel compute DAGs, tracing, and fused SIMD kernels.
  - [`perno-gpu`](perno_gpu/README.md) — Experimental bridge for Modular MAX GPU workloads.
- **For AI Coding Agents & Contributors**
  - [`AGENTS.md`](AGENTS.md) — Concise guide for AI coding agents consuming or contributing to Perno (also referenced by [`CLAUDE.md`](CLAUDE.md)).
  - [Architecture (`DESIGN.md`)](DESIGN.md) — Detailed internal design specification.
  - [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Security Policy](SECURITY.md)

## Development

```bash
pixi run test-all
pixi run format
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full test, sanitizer, benchmark, and packaging workflow.

## License

Core `perno` and `perno-compute` are licensed under the [Apache License, Version 2.0](LICENSE). Optional `perno-gpu` integration code is Apache-2.0; using it with Modular's MAX SDK remains subject to the MAX License.
