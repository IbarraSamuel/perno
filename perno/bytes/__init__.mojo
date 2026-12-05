"""Option B zero-copy wire currency: `Bytes`, `BytesMut`, and `BufChain`.

Shared buffer types for Perno companion protocol crates (`perno-http`,
`perno-tls`, `perno-ws`, `perno-pg`, `perno-redis`):

- `Bytes`: immutable, atomically refcounted byte slice. `copy()` / `slice()` /
  `split_to()` / `split_off()` / `advance()` are O(1) and never copy payload
  bytes; `Bytes.from_static(...)` wraps static data with zero allocations.
- `BytesMut`: uniquely owned growable buffer (`reserve`, `extend`,
  `split_to`/`split_off` into disjoint views of one allocation, O(1)
  `freeze()` into `Bytes`).
- `BufChain`: ordered chain of `Bytes` segments that fills POSIX `iovec`
  arrays for zero-copy `writev`/`sendmsg` and consumes partial writes via
  `advance(n)`.

Layer-0 hot paths are untouched: these types live in an opt-in package and
only allocate when the caller creates or grows a buffer.
"""

from std.atomic import Atomic, Ordering
from std.memory import (
    Allocation,
    Layout,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
    unsafe_memcpy,
)

from perno.core.traits import Send
from perno.sys.socket import iovec


# ===-----------------------------------------------------------------------===#
# Shared Storage Block
# ===-----------------------------------------------------------------------===#


comptime _HDR_BYTES = 16
comptime _BLOCK_ALIGN = 16


struct _BytesHeader(not Movable):
    """16-byte header prefixing every refcounted `Bytes`/`BytesMut` block."""

    var refcount: Atomic[Int64]
    var cap: Int


comptime _BlockLayout = Layout[UInt8, alignment=.of_bytes[_BLOCK_ALIGN]()]
comptime _BlockAlloc = Allocation[UInt8, alignment=.of_bytes[_BLOCK_ALIGN]()]


@inline(.never)
def _block_new(cap: Int) -> Int:
    """Allocates a block with `cap` payload bytes; returns header address."""
    var a = alloc(_BlockLayout(length=_HDR_BYTES + cap))
    var base = a^.unsafe_leak()
    var hdr = base.unsafe_bitcast[_BytesHeader]()
    Pointer(to=hdr[].refcount).unsafe_write(Atomic[Int64](1))
    hdr[].cap = cap
    return Int(base)


@inline(.always)
def _hdr_ptr(addr: Int) -> MutPointer[_BytesHeader, MutUntrackedOrigin]:
    return MutPointer[_BytesHeader, MutUntrackedOrigin](
        unsafe_from_address=addr
    )


@inline(.always)
def _block_data(addr: Int) -> MutPointer[UInt8, MutUntrackedOrigin]:
    return MutPointer[UInt8, MutUntrackedOrigin](
        unsafe_from_address=addr + _HDR_BYTES
    )


@inline(.always)
def _block_retain(addr: Int):
    if addr != 0:
        _ = _hdr_ptr(addr)[].refcount.fetch_add[ordering=Ordering.relaxed](1)


@inline(.always)
def _block_release(addr: Int):
    if addr == 0:
        return
    var prev = _hdr_ptr(addr)[].refcount.fetch_sub[
        ordering=Ordering.acquire_release
    ](1)
    if prev == 1:
        _block_free(addr)


@inline(.never)
def _block_free(addr: Int):
    var cap = _hdr_ptr(addr)[].cap
    var base = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=addr)
    dealloc(
        _BlockAlloc(
            unsafe_owned_ptr=base, layout=_BlockLayout(length=_HDR_BYTES + cap)
        )
    )


@inline(.always)
def _block_refcount(addr: Int) -> Int:
    if addr == 0:
        return 0
    return Int(_hdr_ptr(addr)[].refcount.load[ordering=Ordering.acquire]())


@inline(.always)
def _dangling() -> MutPointer[UInt8, MutUntrackedOrigin]:
    return MutPointer[UInt8, MutUntrackedOrigin].unsafe_dangling()


@inline(.always)
def _clamp(v: Int, lo: Int, hi: Int) -> Int:
    return lo if v < lo else (hi if v > hi else v)


# ===-----------------------------------------------------------------------===#
# Bytes (immutable, refcounted, O(1) slicing)
# ===-----------------------------------------------------------------------===#


struct Bytes(
    Boolable,
    Copyable,
    Defaultable,
    Deinitable,
    Equatable,
    Movable,
    Send,
    Sized,
    Writable,
):
    """Immutable, atomically refcounted, zero-copy byte slice (24 bytes).

    `copy()` bumps a refcount; `slice`, `split_to`, `split_off`, and `advance`
    adjust the view in O(1) without copying payload bytes. Safe to `Send`
    across shards (the payload is immutable and the refcount is atomic).
    """

    var _block: Int
    """Header address of the shared block (`0` for empty/static data)."""
    var _ptr: MutPointer[UInt8, MutUntrackedOrigin]
    var _len: Int

    @inline(.always)
    def __init__(out self):
        self._block = 0
        self._ptr = _dangling()
        self._len = 0

    @doc_hidden
    @inline(.always)
    def __init__(
        out self,
        *,
        _block: Int,
        _ptr: MutPointer[UInt8, MutUntrackedOrigin],
        _len: Int,
    ):
        self._block = _block
        self._ptr = _ptr
        self._len = _len

    @inline(.always)
    def __init__(out self, *, copy: Self):
        _block_retain(copy._block)
        self._block = copy._block
        self._ptr = copy._ptr
        self._len = copy._len

    @inline(.always)
    def __deinit__(deinit self):
        _block_release(self._block)

    @staticmethod
    @inline(.always)
    def from_static(s: StaticString) -> Self:
        """Wraps static string data with zero allocations and zero refcounting.
        """
        return Self(
            _block=0,
            _ptr=s.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
            _len=s.byte_length(),
        )

    @staticmethod
    def copy_from(data: Span[UInt8, _]) -> Self:
        """Allocates a new block and copies `data` into it."""
        var n = len(data)
        if n == 0:
            return Self()
        var blk = _block_new(n)
        var dst = _block_data(blk)
        unsafe_memcpy(dest=dst, src=data.unsafe_ptr(), count=n)
        return Self(_block=blk, _ptr=dst, _len=n)

    @staticmethod
    def copy_from(s: StringSpan) -> Self:
        """Allocates a new block and copies the UTF-8 bytes of `s`."""
        return Self.copy_from(s.as_bytes())

    @inline(.always)
    def __len__(self) -> Int:
        return self._len

    @inline(.always)
    def __bool__(self) -> Bool:
        return self._len != 0

    @inline(.always)
    def is_empty(self) -> Bool:
        return self._len == 0

    @inline(.always)
    def is_static(self) -> Bool:
        """Returns `True` when backed by static (non-refcounted) data."""
        return self._block == 0

    @inline(.always)
    def ref_count(self) -> Int:
        """Returns the shared block refcount (`0` for static/empty)."""
        return _block_refcount(self._block)

    @inline(.always)
    def is_unique(self) -> Bool:
        """Returns `True` when this is the only handle to its block."""
        return self._block != 0 and _block_refcount(self._block) == 1

    @inline(.always)
    def unsafe_ptr(self) -> MutPointer[UInt8, MutUntrackedOrigin]:
        return self._ptr

    @inline(.always)
    def as_span(self) -> Span[UInt8, origin_of(self)]:
        return Span[UInt8, origin_of(self)](
            unsafe_ptr=self._ptr.unsafe_mut_cast[False]().unsafe_origin_cast[
                origin_of(self)
            ](),
            length=self._len,
        )

    @inline(.always)
    def __getitem__(self, idx: Int) -> UInt8:
        debug_assert(0 <= idx < self._len, "Bytes index out of bounds")
        return self._ptr[unsafe_offset=idx]

    @inline(.always)
    def slice(self, lo: Int, hi: Int) -> Self:
        """Returns an O(1) refcounted view of `self[lo:hi]` (clamped)."""
        var a = _clamp(lo, 0, self._len)
        var b = _clamp(hi, a, self._len)
        _block_retain(self._block)
        return Self(
            _block=self._block, _ptr=self._ptr.unsafe_offset(a), _len=b - a
        )

    @inline(.always)
    def advance(mut self, n: Int):
        """Drops the first `n` bytes from the view (O(1))."""
        var k = _clamp(n, 0, self._len)
        self._ptr = self._ptr.unsafe_offset(k)
        self._len -= k

    @inline(.always)
    def truncate(mut self, n: Int):
        """Shortens the view to at most `n` bytes (O(1))."""
        if n < self._len:
            self._len = n if n > 0 else 0

    @inline(.always)
    def split_to(mut self, at: Int) -> Self:
        """Splits off and returns `self[0:at]`; `self` becomes `self[at:]`."""
        var k = _clamp(at, 0, self._len)
        var head = self.slice(0, k)
        self.advance(k)
        return head^

    @inline(.always)
    def split_off(mut self, at: Int) -> Self:
        """Splits off and returns `self[at:]`; `self` becomes `self[0:at]`."""
        var k = _clamp(at, 0, self._len)
        var tail = self.slice(k, self._len)
        self._len = k
        return tail^

    def __eq__(self, other: Self) -> Bool:
        if self._len != other._len:
            return False
        for i in range(self._len):
            if self._ptr[unsafe_offset=i] != other._ptr[unsafe_offset=i]:
                return False
        return True

    def __eq__(self, other: StaticString) -> Bool:
        return self == Self.from_static(other)

    def __ne__(self, other: Self) -> Bool:
        return not (self == other)

    def to_list(self) -> List[UInt8]:
        """Copies the view into a new `List[UInt8]` (allocates)."""
        var out = List[UInt8](capacity=self._len)
        for i in range(self._len):
            out.append(self._ptr[unsafe_offset=i])
        return out^

    def write_to(self, mut writer: Some[Writer]):
        writer.write('b"')
        for i in range(self._len):
            var c = self._ptr[unsafe_offset=i]
            if c >= 0x20 and c < 0x7F and c != 0x22 and c != 0x5C:
                writer.write(Codepoint(c))
            else:
                comptime hex = "0123456789abcdef"
                writer.write(
                    "\\x",
                    hex[byte=Int(c >> 4)],
                    hex[byte=Int(c & 0xF)],
                )
        writer.write('"')


# ===-----------------------------------------------------------------------===#
# BytesMut (unique growable buffer, O(1) freeze/split)
# ===-----------------------------------------------------------------------===#


struct BytesMut(Defaultable, Deinitable, Movable, Send, Sized, Writable):
    """Uniquely owned, growable byte buffer with O(1) `freeze()` into `Bytes`.

    `split_to` / `split_off` hand out disjoint mutable views of the same block
    (refcounted), so a decoder can carve frames off the front of a read buffer
    without copying. Growing past the view's capacity reallocates.
    """

    var _block: Int
    var _ptr: MutPointer[UInt8, MutUntrackedOrigin]
    var _len: Int
    var _cap: Int

    @inline(.always)
    def __init__(out self):
        self._block = 0
        self._ptr = _dangling()
        self._len = 0
        self._cap = 0

    def __init__(out self, *, capacity: Int):
        self = Self()
        if capacity > 0:
            self._block = _block_new(capacity)
            self._ptr = _block_data(self._block)
            self._cap = capacity

    @doc_hidden
    @inline(.always)
    def __init__(
        out self,
        *,
        _block: Int,
        _ptr: MutPointer[UInt8, MutUntrackedOrigin],
        _len: Int,
        _cap: Int,
    ):
        self._block = _block
        self._ptr = _ptr
        self._len = _len
        self._cap = _cap

    @inline(.always)
    def __deinit__(deinit self):
        _block_release(self._block)

    @inline(.always)
    def __len__(self) -> Int:
        return self._len

    @inline(.always)
    def is_empty(self) -> Bool:
        return self._len == 0

    @inline(.always)
    def capacity(self) -> Int:
        return self._cap

    @inline(.always)
    def spare_capacity(self) -> Int:
        return self._cap - self._len

    @inline(.always)
    def unsafe_ptr(self) -> MutPointer[UInt8, MutUntrackedOrigin]:
        return self._ptr

    @inline(.always)
    def as_span(self) -> Span[UInt8, origin_of(self)]:
        return Span[UInt8, origin_of(self)](
            unsafe_ptr=self._ptr.unsafe_mut_cast[False]().unsafe_origin_cast[
                origin_of(self)
            ](),
            length=self._len,
        )

    @inline(.always)
    def as_mut_span(mut self) -> Span[mut=True, UInt8, origin_of(self)]:
        return Span[mut=True, UInt8, origin_of(self)](
            unsafe_ptr=self._ptr.unsafe_origin_cast[origin_of(self)](),
            length=self._len,
        )

    @inline(.always)
    def __getitem__(self, idx: Int) -> UInt8:
        debug_assert(0 <= idx < self._len, "BytesMut index out of bounds")
        return self._ptr[unsafe_offset=idx]

    @inline(.always)
    def __setitem__(mut self, idx: Int, value: UInt8):
        debug_assert(0 <= idx < self._len, "BytesMut index out of bounds")
        self._ptr[unsafe_offset=idx] = value

    @inline(.never)
    def _grow(mut self, additional: Int):
        var need = self._len + additional
        # Reclaim the front of a uniquely owned block before reallocating.
        if self._block != 0 and _block_refcount(self._block) == 1:
            var blk_cap = _hdr_ptr(self._block)[].cap
            if need <= blk_cap:
                var base = _block_data(self._block)
                for i in range(self._len):
                    base[unsafe_offset=i] = self._ptr[unsafe_offset=i]
                self._ptr = base
                self._cap = blk_cap
                return
        var new_cap = self._cap * 2
        if new_cap < need:
            new_cap = need
        if new_cap < 64:
            new_cap = 64
        var blk = _block_new(new_cap)
        var dst = _block_data(blk)
        if self._len > 0:
            unsafe_memcpy(dest=dst, src=self._ptr, count=self._len)
        _block_release(self._block)
        self._block = blk
        self._ptr = dst
        self._cap = new_cap

    @inline(.always)
    def reserve(mut self, additional: Int):
        """Ensures room for at least `additional` more bytes."""
        if self._len + additional > self._cap:
            self._grow(additional)

    @inline(.always)
    def push(mut self, b: UInt8):
        self.reserve(1)
        self._ptr[unsafe_offset=self._len] = b
        self._len += 1

    def extend(mut self, data: Span[UInt8, _]):
        """Appends `data` (one `memcpy`, growing if needed)."""
        var n = len(data)
        if n == 0:
            return
        self.reserve(n)
        unsafe_memcpy(
            dest=self._ptr.unsafe_offset(self._len),
            src=data.unsafe_ptr(),
            count=n,
        )
        self._len += n

    def extend(mut self, s: StringSpan):
        self.extend(s.as_bytes())

    def extend(mut self, b: Bytes):
        self.extend(b.as_span())

    @inline(.always)
    def put_u16_be(mut self, v: UInt16):
        self.push(UInt8(v >> 8))
        self.push(UInt8(v & 0xFF))

    @inline(.always)
    def put_u32_be(mut self, v: UInt32):
        self.push(UInt8(v >> 24))
        self.push(UInt8((v >> 16) & 0xFF))
        self.push(UInt8((v >> 8) & 0xFF))
        self.push(UInt8(v & 0xFF))

    @inline(.always)
    def set_len(mut self, n: Int):
        """Sets the initialized length (e.g. after an external write into
        `unsafe_ptr()`); must be `<= capacity()`."""
        debug_assert(0 <= n <= self._cap, "BytesMut.set_len beyond capacity")
        self._len = _clamp(n, 0, self._cap)

    @inline(.always)
    def clear(mut self):
        self._len = 0

    @inline(.always)
    def truncate(mut self, n: Int):
        if n < self._len:
            self._len = n if n > 0 else 0

    @inline(.always)
    def advance(mut self, n: Int):
        """Drops the first `n` bytes (O(1); capacity shrinks accordingly)."""
        var k = _clamp(n, 0, self._len)
        self._ptr = self._ptr.unsafe_offset(k)
        self._len -= k
        self._cap -= k

    def split_to(mut self, at: Int) -> Self:
        """Splits off `self[0:at]` as a disjoint view of the same block (O(1)).
        """
        var k = _clamp(at, 0, self._len)
        _block_retain(self._block)
        var head = Self(_block=self._block, _ptr=self._ptr, _len=k, _cap=k)
        self._ptr = self._ptr.unsafe_offset(k)
        self._len -= k
        self._cap -= k
        return head^

    def split_off(mut self, at: Int) -> Self:
        """Splits off `self[at:]` (and spare capacity) as a disjoint view (O(1)).
        """
        var k = _clamp(at, 0, self._len)
        _block_retain(self._block)
        var tail = Self(
            _block=self._block,
            _ptr=self._ptr.unsafe_offset(k),
            _len=self._len - k,
            _cap=self._cap - k,
        )
        self._len = k
        self._cap = k
        return tail^

    @inline(.always)
    def split(mut self) -> Self:
        """Splits off all initialized bytes, leaving spare capacity in `self`.
        """
        return self.split_to(self._len)

    @inline(.always)
    def freeze(deinit self) -> Bytes:
        """Converts into an immutable `Bytes` in O(1) (no copy)."""
        if self._len == 0:
            _block_release(self._block)
            return Bytes()
        return Bytes(_block=self._block, _ptr=self._ptr, _len=self._len)

    def write_to(self, mut writer: Some[Writer]):
        writer.write("BytesMut(len=", self._len, ", cap=", self._cap, ")")


# ===-----------------------------------------------------------------------===#
# BufChain (iovec-ready chain of Bytes)
# ===-----------------------------------------------------------------------===#


struct BufChain(Defaultable, Deinitable, Movable, Send, Sized, Writable):
    """Ordered chain of `Bytes` segments for zero-copy vectored writes.

    `fill_iovecs` exposes the remaining segments as POSIX `iovec`s (for
    `writev`/`sendmsg`), and `advance(n)` consumes `n` written bytes across
    segment boundaries, so a short `writev` never loses or resends data.
    """

    var _segs: List[Bytes]
    var _head: Int
    var _total: Int

    @inline(.always)
    def __init__(out self):
        self._segs = List[Bytes]()
        self._head = 0
        self._total = 0

    def __init__(out self, *, capacity: Int):
        self._segs = List[Bytes](capacity=capacity)
        self._head = 0
        self._total = 0

    @inline(.always)
    def __len__(self) -> Int:
        """Total remaining payload bytes across all segments."""
        return self._total

    @inline(.always)
    def is_empty(self) -> Bool:
        return self._total == 0

    @inline(.always)
    def segment_count(self) -> Int:
        """Number of remaining (non-empty) segments."""
        return len(self._segs) - self._head

    def push(mut self, var b: Bytes):
        """Appends a segment (empty segments are dropped)."""
        if b.is_empty():
            return
        self._total += len(b)
        self._segs.append(b^)

    def push(mut self, var b: BytesMut):
        self.push(b^.freeze())

    def fill_iovecs(
        self, iov: MutPointer[iovec, MutUntrackedOrigin], max_iov: Int
    ) -> Int:
        """Writes up to `max_iov` `iovec`s for the remaining segments; returns count.
        """
        var n = 0
        var i = self._head
        while i < len(self._segs) and n < max_iov:
            ref seg = self._segs[i]
            iov[unsafe_offset=n] = iovec(
                Optional(seg._ptr.unsafe_bitcast[NoneType]()),
                UInt(len(seg)),
            )
            n += 1
            i += 1
        return n

    def advance(mut self, n: Int):
        """Consumes `n` bytes from the front (after a possibly short `writev`).
        """
        var rem = _clamp(n, 0, self._total)
        self._total -= rem
        while rem > 0 and self._head < len(self._segs):
            ref seg = self._segs[self._head]
            var l = len(seg)
            if rem < l:
                seg.advance(rem)
                rem = 0
            else:
                rem -= l
                seg = Bytes()
                self._head += 1
        if self._head == len(self._segs):
            self._segs.clear()
            self._head = 0

    def pop_front(mut self) -> Optional[Bytes]:
        """Removes and returns the first remaining segment."""
        if self._head >= len(self._segs):
            return None
        var out = self._segs[self._head].copy()
        self._segs[self._head] = Bytes()
        self._head += 1
        self._total -= len(out)
        if self._head == len(self._segs):
            self._segs.clear()
            self._head = 0
        return out^

    def to_bytes(self) -> Bytes:
        """Concatenates the remaining segments into one `Bytes`.

        O(1) when there is a single segment; otherwise allocates once.
        """
        if self.segment_count() == 1:
            return self._segs[self._head].copy()
        var out = BytesMut(capacity=self._total)
        for i in range(self._head, len(self._segs)):
            out.extend(self._segs[i])
        return out^.freeze()

    def clear(mut self):
        self._segs.clear()
        self._head = 0
        self._total = 0

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "BufChain(len=",
            self._total,
            ", segments=",
            self.segment_count(),
            ")",
        )
