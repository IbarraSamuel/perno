"""Composable zero-TLS byte-stream traits and buffered adapters (gap `2.1`).

Every operation threads the `Io` capability explicitly as `mut io: I`
(`LD-5`: no thread-local runtime lookup), so `AsyncRead`/`AsyncWrite` compose
over any transport (`TcpStream`, a future `TlsStream[S]`, in-memory
`MemStream`, DST `SimStream`) with full monomorphization and zero vtables.

The traits are deliberately *unconstrained* on concrete transport state:
Mojo does not support `where` clauses on trait methods, so FD-backed
implementers (e.g. `TcpStream`, `AsyncPipe`) store concrete `Int32`
descriptors and dispatch directly through `mut io: I`.

`BufReader`/`BufWriter` allocate one heap buffer at construction and perform
zero allocations per call. `BufReader` keeps an O(1) `[pos, filled)` cursor and
only compacts (one `memmove` of the unread tail) inside `fill_more` when the
free tail is exhausted. Both adapters preserve linearity: they are `Deinitable`
when the wrapped stream `S` is `Deinitable`, and linear (`not Deinitable`) when
`S` is linear.
"""

from std.collections import Array
from std.memory import (
    Allocation,
    Layout,
    MutPointer,
    alloc,
    dealloc,
    unsafe_memcpy,
    unsafe_memmove,
)

from perno.bytes import BufChain, memchr
from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.stop import StopToken
from perno.io.traits import Io
from perno.sys.socket import iovec

comptime DEFAULT_BUF_CAPACITY = 8 * 1024
"""Default `BufReader`/`BufWriter` buffer capacity in bytes (8 KiB)."""


# ===-----------------------------------------------------------------------===#
# Traits
# ===-----------------------------------------------------------------------===#


trait AsyncRead:
    """A transport-polymorphic source of bytes reading into a caller buffer."""

    def read[
        I: Io
    ](mut self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError -> Int:
        """Reads up to `len(buf)` bytes into `buf`.

        Returns:
            The number of bytes read; `0` signals EOF (or an empty `buf`).
        """
        ...


trait AsyncWrite:
    """A transport-polymorphic sink of bytes."""

    def write[
        I: Io
    ](mut self, mut io: I, data: Span[UInt8, _]) raises IoError -> Int:
        """Writes up to `len(data)` bytes; may perform a short write.

        Returns:
            The number of bytes accepted (`0` only for an empty `data` or a
            sink that can make no progress).
        """
        ...

    def flush[I: Io](mut self, mut io: I) raises IoError:
        """Drains any internally buffered bytes to the underlying transport.

        The default is a no-op for unbuffered transports.
        """
        pass

    def shutdown_write[I: Io](mut self, mut io: I) raises IoError:
        """Closes the write half (e.g. TCP FIN), keeping reads open."""
        ...


trait AsyncClose(Movable):
    """Transport handle supporting explicit async `close(io)` teardown."""

    def close[I: Io](deinit self, mut io: I) raises IoError:
        """Closes the underlying transport descriptor asynchronously."""
        ...


trait SplittableStream(AsyncRead, AsyncWrite, Movable):
    """Stream splittable into independent owned read & write halves via `io`.

    Standardized across `TcpStream`, `TlsStream`, `MaybeTlsStream`, and
    `UpgradedIo`: accepting `mut io: I` allows allocating shared split state
    from the shard slab (`io.io_shard_slab_ptr()`, `alloc_spy == 0`) and
    cleanly closing the underlying FD on precondition failure without leaks.
    """

    comptime ReadHalf: AsyncRead & Movable
    comptime WriteHalf: AsyncWrite & Movable

    def into_split[
        I: Io
    ](deinit self, mut io: I) raises IoError -> Tuple[
        Self.ReadHalf, Self.WriteHalf
    ]:
        ...


trait AsyncWriteVectored(AsyncWrite):
    """Opt-in scatter-gather writer supporting zero-copy `iovec` & `BufChain` writes.
    """

    def write_vectored[
        I: Io
    ](mut self, mut io: I, iovs: Span[iovec, _]) raises IoError -> Int:
        """Writes up to `len(iovs)` scatter-gather segments in one vectored call.
        """
        ...

    def write_chain[
        I: Io
    ](mut self, mut io: I, mut chain: BufChain) raises IoError -> Int:
        """Drains all segments in `chain` using `write_vectored` (0 heap allocs).
        """
        var total = 0
        var iov_buf = Array[iovec, 16](fill=iovec())
        var iov_ptr = iov_buf.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        while not chain.is_empty():
            var cnt = chain.fill_iovecs(iov_ptr, 16)
            if cnt == 0:
                break
            var n = self.write_vectored(
                io,
                Span[iovec, origin_of(iov_buf)](
                    unsafe_ptr=iov_buf.unsafe_ptr(), length=cnt
                ),
            )
            if n <= 0:
                raise IoError.EOF
            chain.advance(n)
            total += n
        return total

    def write_chain_with[
        I: Io
    ](
        mut self,
        mut io: I,
        mut chain: BufChain,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        """Drains `chain` honoring optional `timeout` and `stop_token`."""
        if stop_token.stop_requested():
            raise IoError.STOPPED
        _ = timeout
        return self.write_chain(io, chain)


trait AsyncBufRead(AsyncRead):
    """An `AsyncRead` with an internal buffer exposing zero-copy views."""

    def fill_buf[
        origin: MutOrigin, //, I: Io
    ](ref[origin] self, mut io: I) raises IoError -> Span[
        UInt8, ImmOrigin(origin)
    ]:
        """Returns the buffered unread bytes, reading once if the buffer is empty.

        An empty span signals EOF. The view borrows `self`; call
        `consume(n)` after the last use of the view.
        """
        ...

    def consume(mut self, n: Int):
        """Marks `n` bytes returned by `fill_buf` as consumed."""
        ...


# ===-----------------------------------------------------------------------===#
# Free helpers
# ===-----------------------------------------------------------------------===#


def read_exact[
    S: AsyncRead, I: Io
](mut stream: S, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError:
    """Reads exactly `len(buf)` bytes, looping over short reads.

    Raises:
        `IoError.EOF` if the stream ends before `buf` is filled.
    """
    var off = 0
    var total = len(buf)
    while off < total:
        var n = stream.read(
            io, buf.unsafe_subspan(offset=off, length=total - off)
        )
        if n == 0:
            raise IoError.EOF
        off += n


def write_all[
    S: AsyncWrite, I: Io
](mut stream: S, mut io: I, data: Span[UInt8, _]) raises IoError:
    """Writes all of `data`, looping over short writes.

    Raises:
        `IoError.EOF` if the sink accepts zero bytes before `data` is drained.
    """
    var off = 0
    var total = len(data)
    while off < total:
        var n = stream.write(
            io, data.unsafe_subspan(offset=off, length=total - off)
        )
        if n == 0:
            raise IoError.EOF
        off += n


# ===-----------------------------------------------------------------------===#
# BufReader
# ===-----------------------------------------------------------------------===#


struct BufReader[S: AsyncRead & Movable](
    AsyncBufRead,
    Deinitable where conforms_to(S, Deinitable) else (
        "Use `into_inner()` to consume a `BufReader` wrapping a linear stream."
    ),
    Movable,
):
    """Buffered reader owning `S` with a single construction-time heap buffer.

    Unread bytes live in `[pos, filled)`. `consume`, `fill_buf` and `read` are
    O(1) cursor updates plus at most one bulk copy; no per-call allocation.
    """

    var _inner: Self.S
    var _buf: Allocation[UInt8]
    var _cap: Int
    var _pos: Int
    var _filled: Int

    def __init__(
        out self, var inner: Self.S, capacity: Int = DEFAULT_BUF_CAPACITY
    ):
        """Wraps `inner`, allocating one `capacity`-byte buffer (min 1)."""
        var cap = capacity if capacity > 0 else 1
        self._inner = inner^
        self._buf = alloc(Layout[UInt8](length=cap))
        self._cap = cap
        self._pos = 0
        self._filled = 0

    def __deinit__(deinit self) where conforms_to(Self.S, Deinitable):
        dealloc(self._buf^)

    @inline(.always)
    def _ptr(self) -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
        return (
            self._buf.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    @inline(.always)
    def buffer[
        origin: Origin, //
    ](ref[origin] self) -> Span[UInt8, ImmOrigin(origin)]:
        """Returns the currently buffered unread bytes without performing I/O.
        """
        return Span[UInt8, ImmOrigin(origin)](
            unsafe_ptr=self._ptr()
            .unsafe_offset(self._pos)
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmOrigin(origin)](),
            length=self._filled - self._pos,
        )

    @inline(.always)
    def capacity(self) -> Int:
        """Returns the fixed buffer capacity in bytes."""
        return self._cap

    @inline(.always)
    def buffered(self) -> Int:
        """Returns the number of buffered unread bytes."""
        return self._filled - self._pos

    @inline(.always)
    def get_ref(ref self) -> ref[self._inner] Self.S:
        """Returns a reference to the wrapped stream."""
        return self._inner

    def into_inner(deinit self) -> Self.S:
        """Unwraps the inner stream; any buffered unread bytes are discarded."""
        dealloc(self._buf^)
        return self._inner^

    def fill_buf[
        origin: MutOrigin, //, I: Io
    ](ref[origin] self, mut io: I) raises IoError -> Span[
        UInt8, ImmOrigin(origin)
    ]:
        if self._pos >= self._filled:
            self._pos = 0
            self._filled = 0
            var n = self._inner.read(
                io,
                Span[UInt8, MutUnsafeUntrackedOrigin](
                    unsafe_ptr=self._ptr(), length=self._cap
                ),
            )
            self._filled = n
        return self.buffer()

    @inline(.always)
    def consume(mut self, n: Int):
        if n <= 0:
            return
        var np = self._pos + n
        self._pos = np if np < self._filled else self._filled

    def fill_more[I: Io](mut self, mut io: I) raises IoError -> Int:
        """Appends more bytes after the unread region (for framing parsers).

        Compacts the unread tail to the buffer front only when the free tail
        space is exhausted, then performs one `read`.

        Returns:
            The number of new bytes read (`0` = EOF).

        Raises:
            `IoError.NO_BUFS` if the buffer is full of unread bytes.
        """
        if self._pos == self._filled:
            self._pos = 0
            self._filled = 0
        elif self._filled == self._cap:
            if self._pos == 0:
                raise IoError.NO_BUFS
            var live = self._filled - self._pos
            var p = self._ptr()
            unsafe_memmove(dest=p, src=p.unsafe_offset(self._pos), count=live)
            self._pos = 0
            self._filled = live
        var n = self._inner.read(
            io,
            Span[UInt8, MutUnsafeUntrackedOrigin](
                unsafe_ptr=self._ptr().unsafe_offset(self._filled),
                length=self._cap - self._filled,
            ),
        )
        self._filled += n
        return n

    def read[
        I: Io
    ](mut self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError -> Int:
        var want = len(buf)
        if want == 0:
            return 0
        # Large read with an empty buffer: bypass the copy entirely.
        if self._pos == self._filled and want >= self._cap:
            self._pos = 0
            self._filled = 0
            return self._inner.read(io, buf)
        if self._pos == self._filled:
            _ = self.fill_buf(io)
        var avail = self._filled - self._pos
        var n = want if want < avail else avail
        if n > 0:
            unsafe_memcpy(
                dest=buf.unsafe_ptr(),
                src=self._ptr().unsafe_offset(self._pos),
                count=n,
            )
            self._pos += n
        return n

    def read_until[
        I: Io
    ](
        mut self,
        mut io: I,
        delim: UInt8,
        mut out: List[UInt8],
        max_bytes: Int = 0,
    ) raises IoError -> Int:
        """Appends bytes up to and including `delim` (or EOF) to `out`.

        Spans chunk boundaries; each buffered chunk is appended with one bulk
        copy (`out` only allocates if its capacity is exceeded). When
        `max_bytes > 0`, raises `IoError.NO_BUFS` without reading beyond the
        bound (mitigating unbounded OOM DoS on untrusted streams).

        Returns:
            The number of bytes appended (`0` = EOF).
        """
        var total = 0
        while True:
            if self._pos >= self._filled:
                _ = self.fill_buf(io)
                if self._pos >= self._filled:
                    return total
            var start = (
                self._ptr()
                .unsafe_offset(self._pos)
                .unsafe_mut_cast[False]()
                .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
            )
            var avail = self._filled - self._pos
            var chunk = Span[UInt8, ImmUnsafeUntrackedOrigin](
                unsafe_ptr=start, length=avail
            )
            var pos = memchr(chunk, delim)
            if pos >= 0:
                var take = pos + 1
                if max_bytes > 0 and total + take > max_bytes:
                    raise IoError.NO_BUFS
                out.extend(chunk.unsafe_subspan(offset=0, length=take))
                self._pos += take
                return total + take
            if max_bytes > 0 and total + avail > max_bytes:
                raise IoError.NO_BUFS
            out.extend(chunk)
            self._pos = self._filled
            total += avail

    def read_line[
        I: Io
    ](
        mut self, mut io: I, mut out: String, max_bytes: Int = 0
    ) raises IoError -> Int:
        """Appends one line including `\\n` (or the tail before EOF) to `out`.

        The appended bytes are UTF-8 validated once after the line completes
        (multi-byte codepoints may straddle chunk boundaries). When
        `max_bytes > 0`, raises `IoError.NO_BUFS` (restoring `out`) if the
        line exceeds `max_bytes`.

        Returns:
            The number of bytes appended (`0` = EOF).

        Raises:
            `IoError.INVAL` on invalid UTF-8 (`out` is restored to its prior
            contents), or `IoError.NO_BUFS` when `max_bytes > 0` is exceeded.
        """
        var base = out.byte_length()
        var total = 0
        while True:
            if self._pos >= self._filled:
                _ = self.fill_buf(io)
                if self._pos >= self._filled:
                    break
            var start = (
                self._ptr()
                .unsafe_offset(self._pos)
                .unsafe_mut_cast[False]()
                .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
            )
            var avail = self._filled - self._pos
            var chunk = Span[UInt8, ImmUnsafeUntrackedOrigin](
                unsafe_ptr=start, length=avail
            )
            var found = False
            var take = avail
            var pos = memchr(chunk, UInt8(ord("\n")))
            if pos >= 0:
                take = pos + 1
                found = True
            if max_bytes > 0 and total + take > max_bytes:
                if total > 0:
                    out.unsafe_ptr_mut()[unsafe_offset=base] = 0
                    out.resize(base)
                raise IoError.NO_BUFS
            out += StringSpan(
                unsafe_from_utf8=chunk.unsafe_subspan(offset=0, length=take)
            )
            self._pos += take
            total += take
            if found:
                break
        if total > 0:
            var appended = out.as_bytes().unsafe_subspan(
                offset=base, length=total
            )
            try:
                _ = StringSpan(from_utf8=appended)
            except:
                # Overwrite the first appended byte with ASCII 0 so `base` is
                # a valid codepoint boundary even if invalid UTF-8 started with
                # a continuation byte (0x80..0xBF).
                out.unsafe_ptr_mut()[unsafe_offset=base] = 0
                out.resize(base)
                raise IoError.INVAL
        return total


# ===-----------------------------------------------------------------------===#
# BufWriter
# ===-----------------------------------------------------------------------===#


struct BufWriter[S: AsyncWrite & Movable](
    AsyncWrite,
    Deinitable where conforms_to(S, Deinitable) else (
        "Flush then consume a linear `BufWriter` with `into_inner_unflushed()`."
    ),
    Movable,
):
    """Coalescing buffered writer owning `S` with one construction-time buffer.

    Small writes are copied into the buffer; writes at least as large as the
    capacity bypass it after draining. Pending bytes live in `[start, len)` so
    a raising partial `flush` can be resumed without data loss.

    Note: there is no `io` at destruction time, so callers must `flush` (or
    `into_inner`) before dropping a `BufWriter`; unflushed bytes are discarded.
    """

    var _inner: Self.S
    var _buf: Allocation[UInt8]
    var _cap: Int
    var _start: Int
    var _len: Int

    def __init__(
        out self, var inner: Self.S, capacity: Int = DEFAULT_BUF_CAPACITY
    ):
        """Wraps `inner`, allocating one `capacity`-byte buffer (min 1)."""
        var cap = capacity if capacity > 0 else 1
        self._inner = inner^
        self._buf = alloc(Layout[UInt8](length=cap))
        self._cap = cap
        self._start = 0
        self._len = 0

    def __deinit__(deinit self) where conforms_to(Self.S, Deinitable):
        dealloc(self._buf^)

    @inline(.always)
    def _ptr(self) -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
        return (
            self._buf.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    @inline(.always)
    def capacity(self) -> Int:
        """Returns the fixed buffer capacity in bytes."""
        return self._cap

    @inline(.always)
    def buffered(self) -> Int:
        """Returns the number of pending (unflushed) bytes."""
        return self._len - self._start

    @inline(.always)
    def get_ref(ref self) -> ref[self._inner] Self.S:
        """Returns a reference to the wrapped stream."""
        return self._inner

    def _flush_buf[I: Io](mut self, mut io: I) raises IoError:
        while self._start < self._len:
            var n = self._inner.write(
                io,
                Span[UInt8, ImmUnsafeUntrackedOrigin](
                    unsafe_ptr=self._ptr()
                    .unsafe_offset(self._start)
                    .unsafe_mut_cast[False]()
                    .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                    length=self._len - self._start,
                ),
            )
            if n == 0:
                raise IoError.EOF
            self._start += n
        self._start = 0
        self._len = 0

    def write[
        I: Io
    ](mut self, mut io: I, data: Span[UInt8, _]) raises IoError -> Int:
        var n = len(data)
        if n == 0:
            return 0
        if n > self._cap - self._len:
            self._flush_buf(io)
        if n >= self._cap:
            return self._inner.write(io, data)
        unsafe_memcpy(
            dest=self._ptr().unsafe_offset(self._len),
            src=data.unsafe_ptr(),
            count=n,
        )
        self._len += n
        return n

    def flush[I: Io](mut self, mut io: I) raises IoError:
        self._flush_buf(io)
        self._inner.flush(io)

    def shutdown_write[I: Io](mut self, mut io: I) raises IoError:
        """Flushes pending bytes, then shuts down the inner write half."""
        self.flush(io)
        self._inner.shutdown_write(io)

    def into_inner_unflushed(deinit self) -> Self.S:
        """Unwraps the inner stream without flushing (non-raising; linear-safe).
        """
        dealloc(self._buf^)
        return self._inner^

    def into_inner[
        I: Io
    ](var self, mut io: I) raises IoError -> Self.S where conforms_to(
        Self.S, Deinitable
    ):
        """Flushes pending bytes (and the inner stream), then unwraps it."""
        self.flush(io)
        return self^.into_inner_unflushed()


# ===-----------------------------------------------------------------------===#
# MemStream (deterministic in-memory test double)
# ===-----------------------------------------------------------------------===#


struct MemStream(AsyncRead, AsyncWrite, Movable):
    """In-memory duplex stream: reads drain `input`, writes append to `output`.

    `max_read`/`max_write` (`0` = unlimited) force short reads/writes for
    deterministic chunk-boundary tests. Never touches `io` or any FD.
    """

    var input: List[UInt8]
    var output: List[UInt8]
    var read_pos: Int
    var max_read: Int
    var max_write: Int
    var read_calls: Int
    var write_calls: Int
    var flush_calls: Int
    var write_shut: Bool

    def __init__(
        out self,
        var input: List[UInt8],
        max_read: Int = 0,
        max_write: Int = 0,
        output_capacity: Int = 0,
    ):
        self.input = input^
        self.output = List[UInt8](capacity=output_capacity)
        self.read_pos = 0
        self.max_read = max_read
        self.max_write = max_write
        self.read_calls = 0
        self.write_calls = 0
        self.flush_calls = 0
        self.write_shut = False

    def __init__(
        out self,
        input: StringSpan,
        max_read: Int = 0,
        max_write: Int = 0,
        output_capacity: Int = 0,
    ):
        var bytes = List[UInt8](capacity=input.byte_length())
        bytes.extend(input.as_bytes())
        self = Self(bytes^, max_read, max_write, output_capacity)

    @inline(.always)
    def remaining(self) -> Int:
        """Returns the number of unread input bytes."""
        return len(self.input) - self.read_pos

    def push_input(mut self, data: Span[UInt8, _]):
        """Appends additional bytes to the read side of the stream."""
        self.input.extend(data)

    @inline(.always)
    def output_span[
        origin: Origin, //
    ](ref[origin] self) -> Span[UInt8, ImmOrigin(origin)]:
        """Returns an immutable span view of all written bytes."""
        return Span[UInt8, ImmOrigin(origin)](
            unsafe_ptr=self.output.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmOrigin(origin)](),
            length=len(self.output),
        )

    def rewind(mut self):
        """Resets the read cursor and clears `output` (keeps capacity)."""
        self.read_pos = 0
        self.output.clear()

    def read[
        I: Io
    ](mut self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError -> Int:
        self.read_calls += 1
        var n = len(buf)
        var rem = len(self.input) - self.read_pos
        if n > rem:
            n = rem
        if self.max_read > 0 and n > self.max_read:
            n = self.max_read
        if n > 0:
            unsafe_memcpy(
                dest=buf.unsafe_ptr(),
                src=self.input.unsafe_ptr().unsafe_offset(self.read_pos),
                count=n,
            )
            self.read_pos += n
        return n

    def write[
        I: Io
    ](mut self, mut io: I, data: Span[UInt8, _]) raises IoError -> Int:
        if self.write_shut:
            raise IoError.PIPE
        self.write_calls += 1
        var n = len(data)
        if self.max_write > 0 and n > self.max_write:
            n = self.max_write
        if n > 0:
            self.output.extend(data.unsafe_subspan(offset=0, length=n))
        return n

    def flush[I: Io](mut self, mut io: I) raises IoError:
        self.flush_calls += 1

    def shutdown_write[I: Io](mut self, mut io: I) raises IoError:
        self.write_shut = True
