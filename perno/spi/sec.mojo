"""Compiler-barriered constant-time comparison and memory zeroization (`perno.spi`).

Provides minimal systems-level security hygiene primitives with zero crypto
algorithms and zero external library dependencies (`alloc_spy == 0`, `LD-5`
zero-TLS). Intended for reuse by higher layers (`perno-tls` ticket keys,
`perno-web` HMAC/AEAD/CSRF/API-key verification).
"""

from std.memory import Pointer
from std.sys import inlined_assembly


@inline(.never)
def constant_time_eq(
    a: Span[mut=False, UInt8, _], b: Span[mut=False, UInt8, _]
) -> Bool:
    """Constant-time byte-slice equality guarded by a volatile compiler barrier.

    Returns `False` immediately when `len(a) != len(b)`. For equal-length
    slices, accumulates XOR differences across every byte without data-dependent
    branches and inserts an opaque inline-assembly memory barrier so LLVM cannot
    short-circuit secret comparisons (`alloc_spy == 0`).
    """
    var n = len(a)
    if n != len(b):
        return False
    var diff: UInt8 = 0
    var diff_ptr = Pointer(to=diff).unsafe_bitcast[NoneType]()
    var pa = a.unsafe_ptr()
    var pb = b.unsafe_ptr()
    for i in range(n):
        diff |= pa[unsafe_offset=i] ^ pb[unsafe_offset=i]
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](diff_ptr)
    return diff == 0


@inline(.never)
def secure_zero(buf: Span[mut=True, UInt8, _]):
    """Overwrites `buf` with zero bytes using an opaque compiler barrier.

    Prevents LLVM dead-store elimination when wiping secret key material in
    `__deinit__` across macOS ARM64, Linux x86_64, and Linux aarch64
    (`alloc_spy == 0`).
    """
    var n = len(buf)
    if n == 0:
        return
    var ptr = buf.unsafe_ptr()
    for i in range(n):
        ptr[unsafe_offset=i] = UInt8(0)
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](ptr.unsafe_bitcast[NoneType]())
