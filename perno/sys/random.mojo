"""Thread-safe, zero-TLS OS cryptographic randomness (`arc4random_buf` on macOS, `getrandom` on Linux)."""

from std.ffi import c_size_t, c_ssize_t, c_uint, external_call
from std.memory import Pointer
from std.sys import CompilationTarget, size_of

from perno.core.error import IoError
from perno.sys.posix import errno_val

comptime _GETRANDOM_MAX_CHUNK: Int = 268_435_456  # 256 MiB per syscall


def fill_random(buf: Span[mut=True, UInt8, _]) raises IoError:
    """Fills `buf` with cryptographically secure random bytes from the OS CSPRNG.

    Thread-safe and zero-TLS (`LD-5`):
    - macOS: calls `arc4random_buf(3)` (infallible, kernel-seeded CSPRNG).
    - Linux: loops `getrandom(2)` handling `EINTR` and short reads cleanly.
    """
    var total = len(buf)
    if total == 0:
        return

    comptime if CompilationTarget.is_macos():
        external_call["arc4random_buf", NoneType](
            buf.unsafe_ptr().unsafe_bitcast[NoneType](),
            c_size_t(total),
        )
    elif CompilationTarget.is_linux():
        var filled = 0
        var base = buf.unsafe_ptr()
        while filled < total:
            var rem = total - filled
            var chunk = (
                rem if rem <= _GETRANDOM_MAX_CHUNK else _GETRANDOM_MAX_CHUNK
            )
            var n = external_call["getrandom", c_ssize_t](
                base.unsafe_offset(filled).unsafe_bitcast[NoneType](),
                c_size_t(chunk),
                c_uint(0),
            )
            if n > 0:
                filled += Int(n)
            elif n == 0:
                raise IoError.IO
            else:
                var err = errno_val()
                if err == -IoError.INTR.code:
                    continue
                raise IoError.from_errno(err)
    else:
        raise IoError.NOT_SUPPORTED


def random_u64() raises IoError -> UInt64:
    """Returns a cryptographically secure 64-bit unsigned integer from the OS CSPRNG.
    """
    var val: UInt64 = 0
    var sp = Span[mut=True, UInt8](
        unsafe_ptr=Pointer(to=val).unsafe_bitcast[UInt8](),
        length=size_of[UInt64](),
    )
    fill_random(sp)
    return val
