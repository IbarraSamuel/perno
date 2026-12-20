## Summary

<!-- Briefly describe what this PR changes and why. -->

## Related Issues

<!-- Closes #... / Related to #... -->

## Verification Checklist

See [`CONTRIBUTING.md`](https://github.com/IbarraSamuel/perno/blob/main/CONTRIBUTING.md) for the full test, sanitizer, and packaging matrix.

- [ ] `pixi install --locked` succeeds (or `pixi.lock` intentionally updated)
- [ ] `pixi run --frozen format` produces no diff
- [ ] `pixi run --frozen test-prelude` passes (`<= 55` Tier-1 symbols, no SPI leaks)
- [ ] `pixi run --frozen test-quickstart` passes
- [ ] `pixi run --frozen test-docs` passes (`README.md`, `perno_compute/README.md`, `docs/*.md`, and `examples/*.mojo` compile with `--Werror`)
- [ ] Affected unit / integration / compile-fail tests pass with `PERNO_REQUIRE_ALLOC_SPY=1` (`alloc_spy == 0` on hot paths)
- [ ] Zero `max` / `std.python` imports and zero ambient TLS introduced in core `perno/` (`pixi run --frozen bench-footprint`)
- [ ] Documentation / `CHANGELOG.md` updated if public APIs or behavior changed
