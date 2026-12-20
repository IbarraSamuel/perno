# Perno Documentation

**A fast, zero-allocation, thread-per-core async I/O, TLS, HTTP/1.1 & HTTP/2, and web framework ecosystem written in pure Mojo `1.3.0`.**

Every layer in the Perno stack shares compile-time linear resource safety (`not Deinitable` guards), zero ambient thread-local storage, deterministic simulation testing (`SimProactor`), and lockstep `pixi-build-mojo` packaging (`tag = "v1.3.0"`).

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

| Package | Layer | Overview & Guides | Optional Siblings |
| :--- | :--- | :--- | :--- |
| **[`perno`](perno/index.md)** | Async Runtime | [Getting Started](perno/getting-started.md) · [Benchmarks](perno/benchmarks.md) · [Compatibility](perno/compatibility.md) | [`perno-compute`](perno/perno-compute.md), [`perno-gpu`](perno/perno-gpu.md) |
| **[`perno-tls`](perno-tls/index.md)** | Transport Security | [Getting Started](perno-tls/getting-started.md) · [Benchmarks](perno-tls/benchmarks.md) · [Compatibility](perno-tls/compatibility.md) | — |
| **[`perno-http`](perno-http/index.md)** | Protocol Engine | [Getting Started](perno-http/getting-started.md) · [Benchmarks](perno-http/benchmarks.md) · [Compatibility](perno-http/compatibility.md) | [`perno-compress`](perno-http/perno-compress.md), [`perno-ws`](perno-http/perno-ws.md) |
| **[`perno-web`](perno-web/index.md)** | Web Framework | [Getting Started](perno-web/getting-started.md) · [Benchmarks](perno-web/benchmarks.md) · [Compatibility](perno-web/compatibility.md) | [`perno-web-mojn`](perno-web/perno-web-mojn.md) |

---

## Quick Install (`pixi-build-mojo`, Mojo `1.3.0`)

All four Perno repositories share a lockstep `v1.3.0` tag matching **Mojo `1.3.0`** (`.mojoc` archives require an exact `mojo-compiler` match — see [Compatibility & Packaging](perno/compatibility.md)):

```toml
[workspace]
name = "my-perno-app"
version = "0.2.0"
channels = ["https://conda.modular.com/max/", "conda-forge"]
platforms = ["osx-arm64", "linux-64", "linux-aarch64"]
preview = ["pixi-build"]

[dependencies]
mojo = "==1.3.0"
# Pick the layer you need (Pixi resolves transitive Perno dependencies automatically):
perno = { git = "https://github.com/IbarraSamuel/perno", tag = "v1.3.0" }
# perno-tls = { git = "https://github.com/IbarraSamuel/perno-tls", tag = "v1.3.0" }
# perno-http = { git = "https://github.com/IbarraSamuel/perno-http", tag = "v1.3.0" }
# perno-web = { git = "https://github.com/IbarraSamuel/perno-web", tag = "v1.3.0" }
```

```bash
pixi install
pixi run mojo run --Werror main.mojo
```

---

## Choosing Where to Start

- **Building a REST/JSON API, WebSockets, SSE, or full web service?** Start with **[`perno-web`](perno-web/getting-started.md)**.
- **Need raw HTTP/1.1 & HTTP/2 server control, a pooled HTTPS client, or Sans-I/O codecs?** Start with **[`perno-http`](perno-http/getting-started.md)**.
- **Integrating OpenSSL 3.x TLS 1.2/1.3, mTLS, ALPN, or SNI hot reload into custom protocols?** Start with **[`perno-tls`](perno-tls/getting-started.md)**.
- **Building a custom async network service, RPC engine, DST protocol test, or parallel compute pipeline?** Start with **[`perno`](perno/getting-started.md)**.
