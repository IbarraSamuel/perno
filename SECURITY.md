# Security Policy

## Supported Versions

| Version | Mojo Baseline | Supported |
| :--- | :---: | :---: |
| `0.2.x` | `mojo == 1.3.0` | Yes |
| `< 0.2.0` | — | No |

---

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for undisclosed security vulnerabilities.

Instead, report security issues privately via **GitHub Security Advisories**:

- https://github.com/IbarraSamuel/perno/security/advisories/new

Please include:

1. Affected package(s) (`perno`, `perno-compute`, or `perno-gpu`) and version / commit SHA.
2. Platform and kernel details (OS, architecture, proactor backend such as `IoUringProactor`, `KqueueProactor`, or `EpollProactor`).
3. A minimal reproduction snippet or crash trace (and whether ASan/TSan/DST triggers it).
4. Assessment of potential impact (memory safety, FD/resource exhaustion, symlink/TOCTOU escape, DoS, etc.).

We aim to acknowledge reports within **3 business days** and coordinate a fix and advisory disclosure timeline with the reporter.

---

## Security Architecture & Scope

- **Compile-time memory & resource safety**: Linear (`not Deinitable`) guards (`BufLease`, `InFlightOp`, `Closing*`, `ClosingTempFile`) and origin-tracked views prevent buffer use-after-free, forgotten I/O cancellations, and leaked descriptors at compile time (enforced by 37 compile-fail fixtures in `tests/compile_fail/` and ASan/UBSan/TSan CI suites).
- **TOCTOU-safe filesystem primitives**: Directory-relative `File.open_dir`, `File.open_at` (`O_NOFOLLOW`/`O_DIRECTORY`), `OpenOptions.create_new(0o600)` (`O_EXCL`), `File.create_unique_at` (CSPRNG-seeded), linear `ClosingTempFile`, `remove_file_at`, and off-reactor `canonicalize` help downstream frameworks prevent symlink and path-traversal races.
- **Security hygiene primitives (zero crypto algorithms in core `perno`)**: Core `perno` provides OS CSPRNG (`fill_random`, `random_u64` via `arc4random_buf`/`getrandom`) and compiler-barriered `perno.spi.{constant_time_eq, secure_zero}`. TLS and cryptographic protocol implementations live in [`perno-tls`](https://github.com/IbarraSamuel/perno-tls).
- **Further reading**: See [`docs/layer0-p2300-and-linear-safety.md`](docs/layer0-p2300-and-linear-safety.md), [`docs/troubleshooting.md`](docs/troubleshooting.md), and [`docs/compatibility.md`](docs/compatibility.md).
