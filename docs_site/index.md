# Perno Documentation

**A fast, thread-per-core async I/O, TLS, HTTP/1.1 & HTTP/2, and web framework stack written in pure Mojo `1.3.0`.**

Every package in the Perno family is designed for predictable low latency, compile-time resource safety, and deterministic testing — and they all fit together seamlessly so you can start at the exact layer you need.

---

## Ecosystem Stack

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

---

## Packages

| Package | Role | Key Guides | Optional Add-Ons |
| :--- | :--- | :--- | :--- |
| **[`perno`](perno/index.md)** | Async runtime | [Getting Started](perno/getting-started.md) · [Benchmarks](perno/benchmarks.md) · [Compatibility](perno/compatibility.md) | [`perno-compute`](perno/perno-compute.md), [`perno-gpu`](perno/perno-gpu.md) |
| **[`perno-tls`](perno-tls/index.md)** | Transport security | [Getting Started](perno-tls/getting-started.md) · [Benchmarks](perno-tls/benchmarks.md) · [Compatibility](perno-tls/compatibility.md) | — |
| **[`perno-http`](perno-http/index.md)** | Protocol engine | [Getting Started](perno-http/getting-started.md) · [Benchmarks](perno-http/benchmarks.md) · [Compatibility](perno-http/compatibility.md) | [`perno-compress`](perno-http/perno-compress.md), [`perno-ws`](perno-http/perno-ws.md) |
| **[`perno-web`](perno-web/index.md)** | Web framework | [Getting Started](perno-web/getting-started.md) · [Benchmarks](perno-web/benchmarks.md) · [Compatibility](perno-web/compatibility.md) | [`perno-web-mojn`](perno-web/perno-web-mojn.md) |

---

## Quick Install

Add the single package you need to your `pixi.toml` — Pixi resolves the rest of the Perno stack automatically. Precompiled Mojo archives require an exact `mojo = "==1.3.0"` pin (see [Compatibility & Packaging](perno/compatibility.md)):

```toml
[workspace]
name = "my-perno-app"
version = "0.2.0"
channels = ["https://conda.modular.com/max/", "conda-forge"]
platforms = ["osx-arm64", "linux-64", "linux-aarch64"]
preview = ["pixi-build"]

[dependencies]
mojo = "==1.3.0"
# Pick the layer you need:
perno = { git = "https://github.com/IbarraSamuel/perno", tag = "v1.3.2" }
# perno-tls = { git = "https://github.com/IbarraSamuel/perno-tls", tag = "v1.3.3" }
# perno-http = { git = "https://github.com/IbarraSamuel/perno-http", tag = "v1.3.3" }
# perno-web = { git = "https://github.com/IbarraSamuel/perno-web", tag = "v1.3.3" }
```

```bash
pixi install
pixi run mojo run --Werror main.mojo
```

---

## Where Should I Start?

- **Building a REST API, WebSocket app, SSE stream, or web service?** Start with **[`perno-web`](perno-web/getting-started.md)**.
- **Need raw HTTP/1.1 & HTTP/2 server control or a pooled HTTPS client?** Start with **[`perno-http`](perno-http/getting-started.md)**.
- **Adding TLS 1.2/1.3, mTLS, ALPN, or live certificate reload to custom TCP protocols?** Start with **[`perno-tls`](perno-tls/getting-started.md)**.
- **Building a custom async runtime service, RPC protocol, simulation test, or parallel compute job?** Start with **[`perno`](perno/getting-started.md)**.

## Using AI Coding Agents?

Every repository in the Perno family includes a root `AGENTS.md` (plus a `CLAUDE.md` pointer and focused `AGENTS.md` files inside optional sibling packages) documenting exact public imports, common Mojo 1.3.0 compiler traps, and test commands:

- [`perno/AGENTS.md`](https://github.com/IbarraSamuel/perno/blob/main/AGENTS.md)
- [`perno-tls/AGENTS.md`](https://github.com/IbarraSamuel/perno-tls/blob/main/AGENTS.md)
- [`perno-http/AGENTS.md`](https://github.com/IbarraSamuel/perno-http/blob/main/AGENTS.md)
- [`perno-web/AGENTS.md`](https://github.com/IbarraSamuel/perno-web/blob/main/AGENTS.md)
