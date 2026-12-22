"""Option B zero-copy wire currency: `Bytes`, `BytesMut`, `BytesBatch`,
`BytesSlabPool`, `BufChain`, and portable SIMD byte/UTF-8 scanners.

Shared buffer types for Perno companion protocol crates (`perno-http`,
`perno-tls`, `perno-ws`, `perno-pg`, `perno-redis`, `perno-web`):

- `Bytes`: immutable, atomically refcounted byte slice (24 bytes, `Send`,
  `Hashable`, `Equatable`). `copy()` / `slice()` / `split_to()` / `split_off()`
  / `advance()` are O(1) and never copy payload bytes; empty results release
  their backing block so 0-length views never pin large slabs. `from_static()`
  wraps static data with zero allocations and zero refcounting; `try_mut()`
  recovers unique mutable ownership in O(1).
- `BytesMut`: uniquely owned growable buffer (`Writer`, `reserve`, `extend`,
  `writable_spare_span` / `commit_written`, `reclaim_if_unique`, `split_to` /
  `split_off` into disjoint views of one allocation, O(1) `freeze()` into
  `Bytes`, and `split_to_batch()` for batched-refcount slicing).
- `BytesBatch`: immutable frozen slice batch holding 1 anchor reference plus
  `slice_count` pre-reserved slice references in a single atomic `fetch_add`,
  enabling zero-atomic `batch.slice(lo, hi)` carving while keeping `Bytes: Send`.
- `BytesSlabPool`: reusable pool of `BytesMut` slabs reclaiming uniquely owned
  blocks in-place for steady-state `alloc_spy == 0`.
- `BufChain`: ordered chain of `Bytes` segments that fills POSIX `iovec`
  arrays for zero-copy `writev`/`sendmsg`, moves out segments in `pop_front()`
  with zero atomic RMWs, and incrementally compacts consumed head slots on
  backpressured streams.
- Portable SIMD byte scanners (`validate_utf8`, `memchr`, `memrchr`,
  `find_crlf`, `find_crlf_crlf`, `find_subslice`, `ascii_to_lower`,
  `ascii_to_lower_in_place`) using `pack_bits` + `count_trailing_zeros` /
  `count_leading_zeros` with zero private compiler/SIMD intrinsics.

Layer-0 hot paths are untouched: these types live in an opt-in package and
only allocate when the caller creates or grows a buffer.
"""

from std.atomic import Atomic, Ordering
from std.bit import count_leading_zeros, count_trailing_zeros
from std.hash import Hasher
from std.memory import (
    Allocation,
    ImmPointer,
    Layout,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
    pack_bits,
    unsafe_memcmp,
    unsafe_memcpy,
    unsafe_memmove,
)
from std.sys.info import simd_width_of

from perno.core.traits import Send
from perno.sys.socket import iovec


# ===-----------------------------------------------------------------------===#
# Shared Storage Block
# ===-----------------------------------------------------------------------===#


comptime _HDR_BYTES = 16
comptime _BLOCK_ALIGN = 16
comptime _BYTE_SIMD_WIDTH: Int = (
    16 if simd_width_of[DType.uint8]()
    < 16 else (
        64 if simd_width_of[DType.uint8]()
        > 64 else simd_width_of[DType.uint8]()
    )
)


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
def _hdr_ptr(addr: Int) -> MutPointer[_BytesHeader, MutUnsafeUntrackedOrigin]:
    return MutPointer[_BytesHeader, MutUnsafeUntrackedOrigin](
        unsafe_from_address=addr
    )


@inline(.always)
def _block_data(addr: Int) -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
    return MutPointer[UInt8, MutUnsafeUntrackedOrigin](
        unsafe_from_address=addr + _HDR_BYTES
    )


@inline(.always)
def _block_retain(addr: Int):
    if addr != 0:
        _ = _hdr_ptr(addr)[].refcount.fetch_add[ordering=Ordering.relaxed](1)


@inline(.always)
def _block_retain_many(addr: Int, n: Int):
    if addr != 0 and n > 0:
        _ = _hdr_ptr(addr)[].refcount.fetch_add[ordering=Ordering.relaxed](
            Int64(n)
        )


@inline(.always)
def _block_release(addr: Int):
    if addr == 0:
        return
    var prev = _hdr_ptr(addr)[].refcount.fetch_sub[
        ordering=Ordering.acquire_release
    ](1)
    if prev == 1:
        _block_free(addr)


@inline(.always)
def _block_release_many(addr: Int, n: Int):
    if addr == 0 or n <= 0:
        return
    var prev = _hdr_ptr(addr)[].refcount.fetch_sub[
        ordering=Ordering.acquire_release
    ](Int64(n))
    if prev == Int64(n):
        _block_free(addr)


@inline(.never)
def _block_free(addr: Int):
    var cap = _hdr_ptr(addr)[].cap
    var base = MutPointer[UInt8, MutUnsafeUntrackedOrigin](
        unsafe_from_address=addr
    )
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
def _dangling() -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
    return MutPointer[UInt8, MutUnsafeUntrackedOrigin].unsafe_dangling()


@inline(.always)
def _imm_dangling() -> ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]:
    return ImmPointer[UInt8, ImmUnsafeUntrackedOrigin].unsafe_dangling()


@inline(.always)
def _as_imm(
    ptr: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
) -> ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]:
    return ptr.unsafe_mut_cast[False]().unsafe_origin_cast[
        ImmUnsafeUntrackedOrigin
    ]()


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
    Hashable,
    Movable,
    Send,
    Sized,
    Writable,
):
    """Immutable, atomically refcounted, zero-copy byte slice (24 bytes).

    `copy()` bumps a refcount; `slice`, `split_to`, `split_off`, and `advance`
    adjust the view in O(1) without copying payload bytes. Any operation
    producing a 0-length `Bytes` immediately releases `_block` so empty views
    never pin backing slabs. Safe to `Send` across shards (the payload is
    immutable and the refcount is atomic).
    """

    var _block: Int
    """Header address of the shared block (`0` for empty/static data)."""
    var _ptr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]
    var _len: Int

    @inline(.always)
    def __init__(out self):
        self._block = 0
        self._ptr = _imm_dangling()
        self._len = 0

    @doc_hidden
    @inline(.always)
    def __init__(
        out self,
        *,
        _block: Int,
        _ptr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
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

    @inline(.always)
    def _release_to_empty(mut self):
        _block_release(self._block)
        self._block = 0
        self._ptr = _imm_dangling()
        self._len = 0

    @staticmethod
    @inline(.always)
    def from_static(s: StaticString) -> Self:
        """Wraps static string data with zero allocations and zero refcounting.
        """
        var n = s.byte_length()
        if n == 0:
            return Self()
        return Self(
            _block=0,
            _ptr=s.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            _len=n,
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
        return Self(_block=blk, _ptr=_as_imm(dst), _len=n)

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
    def unsafe_ptr(self) -> ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]:
        return self._ptr

    @inline(.always)
    def as_span(self) -> Span[UInt8, origin_of(self)]:
        return Span[UInt8, origin_of(self)](
            unsafe_ptr=self._ptr.unsafe_origin_cast[origin_of(self)](),
            length=self._len,
        )

    @inline(.always)
    def __getitem__(self, idx: Int) -> UInt8:
        debug_assert(0 <= idx < self._len, "Bytes index out of bounds")
        return self._ptr[unsafe_offset=idx]

    @inline(.always)
    def slice(self, lo: Int, hi: Int) -> Self:
        """Returns an O(1) refcounted view of `self[lo:hi]` (clamped).

        Returns an empty non-pinning `Bytes()` when `lo >= hi`.
        """
        var a = _clamp(lo, 0, self._len)
        var b = _clamp(hi, a, self._len)
        if a == b:
            return Self()
        _block_retain(self._block)
        return Self(
            _block=self._block, _ptr=self._ptr.unsafe_offset(a), _len=b - a
        )

    @inline(.always)
    def advance(mut self, n: Int):
        """Drops the first `n` bytes from the view (O(1)).

        Releases the backing block when the view becomes empty.
        """
        var k = _clamp(n, 0, self._len)
        self._len -= k
        if self._len == 0:
            self._release_to_empty()
        else:
            self._ptr = self._ptr.unsafe_offset(k)

    @inline(.always)
    def truncate(mut self, n: Int):
        """Shortens the view to at most `n` bytes (O(1)).

        Releases the backing block when `n <= 0`.
        """
        if n <= 0:
            self._release_to_empty()
        elif n < self._len:
            self._len = n

    @inline(.always)
    def split_to(mut self, at: Int) -> Self:
        """Splits off and returns `self[0:at]`; `self` becomes `self[at:]`.

        Releases `_block` on whichever side becomes empty without redundant
        refcount traffic.
        """
        var k = _clamp(at, 0, self._len)
        if k == 0:
            return Self()
        if k == self._len:
            var head = Self(_block=self._block, _ptr=self._ptr, _len=self._len)
            self._block = 0
            self._ptr = _imm_dangling()
            self._len = 0
            return head^
        _block_retain(self._block)
        var head = Self(_block=self._block, _ptr=self._ptr, _len=k)
        self._ptr = self._ptr.unsafe_offset(k)
        self._len -= k
        return head^

    @inline(.always)
    def split_off(mut self, at: Int) -> Self:
        """Splits off and returns `self[at:]`; `self` becomes `self[0:at]`.

        Releases `_block` on whichever side becomes empty without redundant
        refcount traffic.
        """
        var k = _clamp(at, 0, self._len)
        if k == self._len:
            return Self()
        if k == 0:
            var tail = Self(_block=self._block, _ptr=self._ptr, _len=self._len)
            self._block = 0
            self._ptr = _imm_dangling()
            self._len = 0
            return tail^
        _block_retain(self._block)
        var tail = Self(
            _block=self._block,
            _ptr=self._ptr.unsafe_offset(k),
            _len=self._len - k,
        )
        self._len = k
        return tail^

    @inline(.always)
    def begin_slice_batch(self, slice_count: Int) -> BytesBatch:
        """Creates a `BytesBatch` over `self` with `slice_count` pre-reserved
        slice references in ONE atomic `fetch_add` (0 atomics for static/empty).
        """
        if self._len == 0:
            return BytesBatch()
        var count = slice_count if slice_count > 0 else 0
        if self._block != 0:
            _block_retain_many(self._block, 1 + count)
            return BytesBatch(
                _block=self._block,
                _ptr=self._ptr,
                _len=self._len,
                _remaining=count,
            )
        return BytesBatch(
            _block=0,
            _ptr=self._ptr,
            _len=self._len,
            _remaining=0,
        )

    def try_mut(mut self) -> Optional[BytesMut]:
        """Attempts to convert a unique `Bytes` into `BytesMut` in O(1) without copying.

        When `self.is_unique()` (`_block != 0` and `ref_count() == 1`),
        transfers ownership of the block with full remaining block capacity into
        a `BytesMut`, resets `self` to empty without releasing `_block`, and
        returns `Optional(bm^)`. Otherwise leaves `self` untouched and returns
        `None`.
        """
        if not self.is_unique():
            return None
        var blk = self._block
        var blk_cap = _hdr_ptr(blk)[].cap
        var rem_cap = blk_cap - (Int(self._ptr) - Int(_block_data(blk)))
        var mut_ptr = self._ptr.unsafe_mut_cast[True]().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var bm = BytesMut(
            _block=blk,
            _ptr=mut_ptr,
            _len=self._len,
            _cap=rem_cap,
        )
        self._block = 0
        self._ptr = _imm_dangling()
        self._len = 0
        return Optional(bm^)

    def try_into_mut(deinit self) -> Optional[BytesMut]:
        """Consuming variant of `try_mut()`; drops `self` and returns `None` if not unique.
        """
        if not self.is_unique():
            _block_release(self._block)
            return None
        var blk = self._block
        var blk_cap = _hdr_ptr(blk)[].cap
        var rem_cap = blk_cap - (Int(self._ptr) - Int(_block_data(blk)))
        var mut_ptr = self._ptr.unsafe_mut_cast[True]().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        return Optional(
            BytesMut(
                _block=blk,
                _ptr=mut_ptr,
                _len=self._len,
                _cap=rem_cap,
            )
        )

    @inline(.always)
    def __eq__(self, other: Self) -> Bool:
        if self._len != other._len:
            return False
        if self._len == 0 or self._ptr == other._ptr:
            return True
        return unsafe_memcmp(self._ptr, other._ptr, self._len) == 0

    @inline(.always)
    def __eq__(self, other: StaticString) -> Bool:
        return self == Self.from_static(other)

    @inline(.always)
    def __ne__(self, other: Self) -> Bool:
        return not (self == other)

    @inline(.always)
    def __hash__[H: Hasher](self, mut hasher: H):
        """Updates `hasher` with the payload bytes of `self`."""
        hasher.update(self.as_span())

    def to_list(self) -> List[UInt8]:
        """Copies the view into a new `List[UInt8]` via one `unsafe_memcpy` (allocates).
        """
        var out = List[UInt8](capacity=self._len)
        if self._len > 0:
            out.resize(unsafe_uninit_length=self._len)
            unsafe_memcpy(dest=out.unsafe_ptr(), src=self._ptr, count=self._len)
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
# BytesBatch (batched-refcount immutable slice dispenser, Bytes remains Send)
# ===-----------------------------------------------------------------------===#


struct BytesBatch(Defaultable, Deinitable, Movable, Send, Sized, Writable):
    """Immutable slice dispenser with pre-reserved batched atomic refcounts.

    Created via `BytesMut.split_to_batch(head_len, slice_count)` or
    `Bytes.begin_slice_batch(slice_count)`. Reserves 1 anchor refcount for its
    own lifetime plus `slice_count` pre-reserved slice refcounts in ONE atomic
    `fetch_add`. Each non-empty `batch.slice(lo, hi)` consumes 1 pre-reserved
    ref with ZERO atomic RMWs while `remaining_refs() > 0` (falling back to
    `_block_retain` if the caller exceeds `slice_count`), and `__deinit__`
    releases the anchor plus any unused refs in ONE `fetch_sub`.
    """

    var _block: Int
    var _ptr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]
    var _len: Int
    var _remaining: Int

    @inline(.always)
    def __init__(out self):
        self._block = 0
        self._ptr = _imm_dangling()
        self._len = 0
        self._remaining = 0

    @doc_hidden
    @inline(.always)
    def __init__(
        out self,
        *,
        _block: Int,
        _ptr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        _len: Int,
        _remaining: Int,
    ):
        self._block = _block
        self._ptr = _ptr
        self._len = _len
        self._remaining = _remaining

    @inline(.always)
    def __deinit__(deinit self):
        if self._block != 0:
            _block_release_many(self._block, 1 + self._remaining)

    @inline(.always)
    def __len__(self) -> Int:
        return self._len

    @inline(.always)
    def is_empty(self) -> Bool:
        return self._len == 0

    @inline(.always)
    def remaining_refs(self) -> Int:
        """Number of pre-reserved zero-atomic slice credits still available."""
        return self._remaining

    @inline(.always)
    def unsafe_ptr(self) -> ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]:
        return self._ptr

    @inline(.always)
    def as_span(ref self) -> Span[UInt8, ImmOrigin(origin_of(self))]:
        """Returns an immutable span over the frozen batch bytes."""
        return Span[UInt8, ImmOrigin(origin_of(self))](
            unsafe_ptr=self._ptr.unsafe_origin_cast[
                ImmOrigin(origin_of(self))
            ](),
            length=self._len,
        )

    @inline(.always)
    def slice(mut self, lo: Int, hi: Int) -> Bytes:
        """Carves `self[lo:hi]` as an owned `Bytes` (clamped).

        - Returns `Bytes()` with 0 ref consumption when `lo >= hi`.
        - Uses 0 atomic RMWs while `remaining_refs() > 0`.
        - Safely falls back to `_block_retain` if caller exceeds `slice_count`.
        """
        var a = _clamp(lo, 0, self._len)
        var b = _clamp(hi, a, self._len)
        if a == b:
            return Bytes()
        if self._block == 0:
            return Bytes(_block=0, _ptr=self._ptr.unsafe_offset(a), _len=b - a)
        if self._remaining > 0:
            self._remaining -= 1
        else:
            _block_retain(self._block)
        return Bytes(
            _block=self._block, _ptr=self._ptr.unsafe_offset(a), _len=b - a
        )

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "BytesBatch(len=",
            self._len,
            ", remaining_refs=",
            self._remaining,
            ")",
        )


# ===-----------------------------------------------------------------------===#
# BytesMut (unique growable buffer, Writer, O(1) freeze/split/batch)
# ===-----------------------------------------------------------------------===#


struct BytesMut(
    Defaultable, Deinitable, Movable, Send, Sized, Writable, Writer
):
    """Uniquely owned, growable byte buffer with O(1) `freeze()` into `Bytes`.

    `split_to` / `split_off` hand out disjoint mutable views of the same block
    (refcounted), so a decoder can carve frames off the front of a read buffer
    without copying. Growing past the view's capacity reclaims the block base
    in-place via `unsafe_memmove` when uniquely owned (`refcount == 1`), or
    reallocates when shared/insufficient. Conforms to `Writer` for direct
    zero-copy formatting and exposes `writable_spare_span` / `commit_written`
    for direct I/O and serializer writes.
    """

    var _block: Int
    var _ptr: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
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
        _ptr: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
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
    def unsafe_ptr(self) -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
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
    def writable_spare_span(
        mut self, min_cap: Int = 0
    ) -> Span[mut=True, UInt8, origin_of(self)]:
        """Ensures at least `min_cap` spare bytes and returns a mutable span
        over the entire spare region starting at `self._len`.

        Call `commit_written(n)` after writing `n` bytes into the span.
        """
        if min_cap > 0 and self.spare_capacity() < min_cap:
            self.reserve(min_cap)
        return Span[mut=True, UInt8, origin_of(self)](
            unsafe_ptr=self._ptr.unsafe_offset(self._len).unsafe_origin_cast[
                origin_of(self)
            ](),
            length=self._cap - self._len,
        )

    @inline(.always)
    def commit_written(mut self, n: Int):
        """Advances `_len` by `n` bytes (safely clamped to `_cap`) after writing
        into `writable_spare_span()`.
        """
        debug_assert(
            n >= 0 and n <= self._cap - self._len,
            "BytesMut.commit_written out of spare bounds",
        )
        if n > 0:
            var spare = self._cap - self._len
            self._len += n if n <= spare else spare

    @inline(.always)
    def reclaim_if_unique(mut self) -> Bool:
        """Reclaims the full backing block in-place when uniquely owned (`refcount == 1`).

        Moves live bytes to the block base via `unsafe_memmove` and restores the
        full block capacity. Returns `True` when uniquely owned, `False` when
        empty/unallocated or shared with other handles.
        """
        if self._block == 0 or _block_refcount(self._block) != 1:
            return False
        var blk_cap = _hdr_ptr(self._block)[].cap
        var base = _block_data(self._block)
        if self._ptr != base:
            if self._len > 0:
                unsafe_memmove(dest=base, src=self._ptr, count=self._len)
            self._ptr = base
        self._cap = blk_cap
        return True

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
                if self._ptr != base:
                    if self._len > 0:
                        unsafe_memmove(
                            dest=base, src=self._ptr, count=self._len
                        )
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
        if additional > 0 and self._len + additional > self._cap:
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
    def write_string(mut self, string: StringSpan):
        """Appends UTF-8 bytes of `string` (`Writer` conformance)."""
        self.extend(string.as_bytes())

    @inline(.always)
    def write_bytes(mut self, bytes: Span[UInt8, _]):
        """Appends raw `bytes` into this buffer."""
        self.extend(bytes)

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
        if k == 0:
            return Self()
        _block_retain(self._block)
        var head = Self(_block=self._block, _ptr=self._ptr, _len=k, _cap=k)
        self._ptr = self._ptr.unsafe_offset(k)
        self._len -= k
        self._cap -= k
        return head^

    def split_to_batch(mut self, head_len: Int, slice_count: Int) -> BytesBatch:
        """Splits off `self[0:head_len]` as an immutable `BytesBatch` with
        `slice_count` pre-reserved slice references in ONE atomic `fetch_add`.

        `self` advances to `self[head_len:]` (retaining its remaining spare
        capacity).
        """
        var k = _clamp(head_len, 0, self._len)
        if k == 0:
            return BytesBatch()
        var count = slice_count if slice_count > 0 else 0
        _block_retain_many(self._block, 1 + count)
        var batch = BytesBatch(
            _block=self._block,
            _ptr=_as_imm(self._ptr),
            _len=k,
            _remaining=count,
        )
        self._ptr = self._ptr.unsafe_offset(k)
        self._len -= k
        self._cap -= k
        return batch^

    def split_off(mut self, at: Int) -> Self:
        """Splits off `self[at:]` (and spare capacity) as a disjoint view (O(1)).
        """
        var k = _clamp(at, 0, self._len)
        var tail_cap = self._cap - k
        if tail_cap == 0:
            return Self()
        _block_retain(self._block)
        var tail = Self(
            _block=self._block,
            _ptr=self._ptr.unsafe_offset(k),
            _len=self._len - k,
            _cap=tail_cap,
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
        return Bytes(
            _block=self._block, _ptr=_as_imm(self._ptr), _len=self._len
        )

    def write_to(self, mut writer: Some[Writer]):
        writer.write("BytesMut(len=", self._len, ", cap=", self._cap, ")")


# ===-----------------------------------------------------------------------===#
# BytesSlabPool (reusable BytesMut slab pool for steady-state alloc_spy == 0)
# ===-----------------------------------------------------------------------===#


struct BytesSlabPool(Defaultable, Deinitable, Movable, Send):
    """Reusable pool of `BytesMut` slabs for steady-state zero-allocation I/O.

    `acquire(min_cap)` returns a cleared `BytesMut` slab with at least `min_cap`
    bytes of capacity, preferring recently released pooled slabs (reclaiming
    uniquely owned blocks in-place for `alloc_spy == 0`). `release(buf^)` clears
    and reclaims unique slabs back into the pool up to `max_slabs`.
    """

    comptime DEFAULT_SLAB_SIZE: Int = 65536
    comptime DEFAULT_MAX_SLABS: Int = 8

    var _pool: List[BytesMut]
    var _slab_size: Int
    var _max_slabs: Int

    def __init__(out self):
        self._pool = List[BytesMut](capacity=Self.DEFAULT_MAX_SLABS)
        self._slab_size = Self.DEFAULT_SLAB_SIZE
        self._max_slabs = Self.DEFAULT_MAX_SLABS

    def __init__(
        out self,
        slab_size: Int,
        max_slabs: Int = Self.DEFAULT_MAX_SLABS,
    ):
        var sz = slab_size if slab_size > 0 else Self.DEFAULT_SLAB_SIZE
        var cap = max_slabs if max_slabs >= 0 else 0
        self._pool = List[BytesMut](capacity=cap)
        self._slab_size = sz
        self._max_slabs = cap

    def __init__(out self, *, max_slabs: Int):
        self = Self(Self.DEFAULT_SLAB_SIZE, max_slabs)

    @inline(.always)
    def pooled_count(self) -> Int:
        """Number of slabs currently cached in the pool."""
        return len(self._pool)

    @inline(.always)
    def slab_size(self) -> Int:
        """Configured default slab allocation size in bytes."""
        return self._slab_size

    @inline(.always)
    def max_slabs(self) -> Int:
        """Maximum number of slabs retained by the pool."""
        return self._max_slabs

    @inline(.always)
    def _take_at(mut self, idx: Int) -> BytesMut:
        var last_idx = len(self._pool) - 1
        if idx == last_idx:
            return self._pool.pop()
        var out = (
            self._pool.unsafe_ptr().unsafe_offset(idx).unsafe_take_pointee()
        )
        var last = self._pool.pop()
        self._pool.unsafe_ptr().unsafe_offset(idx).unsafe_write(last^)
        return out^

    def acquire(mut self, min_cap: Int = 0) -> BytesMut:
        """Acquires a cleared `BytesMut` slab with at least `min_cap` bytes of capacity.
        """
        var need = min_cap if min_cap > 0 else 0
        var i = len(self._pool) - 1
        while i >= 0:
            ref cand = self._pool[i]
            cand.clear()
            _ = cand.reclaim_if_unique()
            if cand.capacity() >= need and (need > 0 or cand.capacity() > 0):
                return self._take_at(i)
            i -= 1
        var alloc_cap = need if need > self._slab_size else self._slab_size
        return BytesMut(capacity=alloc_cap)

    def release(mut self, var buf: BytesMut):
        """Clears, reclaims if unique, and returns `buf` to the pool (up to `max_slabs`).
        """
        if (
            self._max_slabs <= 0
            or buf._block == 0
            or len(self._pool) >= self._max_slabs
        ):
            return
        buf.clear()
        _ = buf.reclaim_if_unique()
        self._pool.append(buf^)

    @inline(.always)
    def clear(mut self):
        """Drops all currently cached slabs from the pool."""
        self._pool.clear()


# ===-----------------------------------------------------------------------===#
# BufChain (iovec-ready chain of Bytes)
# ===-----------------------------------------------------------------------===#


struct BufChain(Defaultable, Deinitable, Movable, Send, Sized, Writable):
    """Ordered chain of `Bytes` segments for zero-copy vectored writes.

    `fill_iovecs` exposes the remaining segments as POSIX `iovec`s (for
    `writev`/`sendmsg`), `advance(n)` consumes `n` written bytes across
    segment boundaries with incremental head compaction so backpressured
    streams never leak unbounded `_segs` storage, and `pop_front()` moves out
    the front segment without atomic refcount RMWs.
    """

    comptime _COMPACT_HEAD_THRESHOLD: Int = 16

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

    @inline(.never)
    def _compact(mut self):
        """Shifts live segments `[self._head : len]` down to `[0 : live]` via
        raw pointer moves with zero atomic RMWs and shrinks `_segs` without
        dropping backing capacity.
        """
        var n = len(self._segs)
        var live = n - self._head
        var p = self._segs.unsafe_ptr()
        for j in range(live):
            var src = p.unsafe_offset(self._head + j)
            var dst = p.unsafe_offset(j)
            var item = src.unsafe_take_pointee()
            src.unsafe_write(Bytes())
            # `dst` holds an empty `Bytes()` (`_block == 0`), so drop is a no-op.
            _ = dst.unsafe_take_pointee()
            dst.unsafe_write(item^)
        self._segs.shrink(live)
        self._head = 0

    @inline(.always)
    def _compact_if_needed(mut self):
        var n = len(self._segs)
        if self._head == n:
            self._segs.clear()
            self._head = 0
        elif self._head >= Self._COMPACT_HEAD_THRESHOLD and self._head * 2 >= n:
            self._compact()

    def push(mut self, var b: Bytes):
        """Appends a segment (empty segments are dropped)."""
        if b.is_empty():
            return
        if (
            self._head > 0
            and len(self._segs) == self._segs.capacity()
            and self._head * 2 >= len(self._segs)
        ):
            self._compact()
        self._total += len(b)
        self._segs.append(b^)

    def push(mut self, var b: BytesMut):
        self.push(b^.freeze())

    def fill_iovecs(
        self, iov: MutPointer[iovec, MutUnsafeUntrackedOrigin], max_iov: Int
    ) -> Int:
        """Writes up to `max_iov` `iovec`s for the remaining segments; returns count.
        """
        var n = 0
        var i = self._head
        while i < len(self._segs) and n < max_iov:
            ref seg = self._segs[i]
            # POSIX `struct iovec.iov_base` is `void*` even for read-only `writev`.
            iov[unsafe_offset=n] = iovec(
                Optional(
                    seg._ptr.unsafe_mut_cast[True]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                    .unsafe_bitcast[NoneType]()
                ),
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
        if self._head > 0:
            self._compact_if_needed()

    def pop_front(mut self) -> Optional[Bytes]:
        """Removes and returns the first remaining segment with zero atomic RMWs.
        """
        if self._head >= len(self._segs):
            return None
        var slot = self._segs.unsafe_ptr().unsafe_offset(self._head)
        var out = slot.unsafe_take_pointee()
        slot.unsafe_write(Bytes())
        self._head += 1
        self._total -= len(out)
        self._compact_if_needed()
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


# ===-----------------------------------------------------------------------===#
# Portable SIMD UTF-8 Validation & Canonical Byte Scanners (0 allocs)
# ===-----------------------------------------------------------------------===#


def validate_utf8(data: Span[UInt8, _]) -> Bool:
    """Validates strict RFC 3629 UTF-8 with portable 64B/16B SIMD ASCII fast-skip.

    Rejects overlong encodings, UTF-16 surrogates (U+D800..U+DFFF), code points
    above U+10FFFF, truncated sequences, and unexpected continuation bytes.
    Zero heap allocations; zero private SIMD/LLVM intrinsics.
    """
    var n = len(data)
    if n == 0:
        return True
    var ptr = data.unsafe_ptr()
    var i = 0
    while i < n:
        # 64-byte portable SIMD ASCII fast-skip (4 x 16B).
        while i + 64 <= n:
            var c0 = ptr.unsafe_load[width=16](i)
            var c1 = ptr.unsafe_load[width=16](i + 16)
            var c2 = ptr.unsafe_load[width=16](i + 32)
            var c3 = ptr.unsafe_load[width=16](i + 48)
            var ored = (c0 | c1) | (c2 | c3)
            if (ored.reduce_or() & UInt8(0x80)) != 0:
                break
            i += 64
        # 16-byte portable SIMD ASCII fast-skip + ctz jump to first non-ASCII byte.
        while i + 16 <= n:
            var c = ptr.unsafe_load[width=16](i)
            var hi_mask = pack_bits(c.ge(SIMD[DType.uint8, 16](UInt8(0x80))))
            if hi_mask != 0:
                i += Int(count_trailing_zeros(hi_mask))
                break
            i += 16
        if i >= n:
            break
        var b0 = ptr[unsafe_offset=i]
        if b0 < 0x80:
            i += 1
            continue
        if b0 >= 0xC2 and b0 <= 0xDF:
            if i + 1 >= n:
                return False
            var b1 = ptr[unsafe_offset=i + 1]
            if (b1 & 0xC0) != 0x80:
                return False
            i += 2
            continue
        if b0 >= 0xE0 and b0 <= 0xEF:
            if i + 2 >= n:
                return False
            var b1 = ptr[unsafe_offset=i + 1]
            var b2 = ptr[unsafe_offset=i + 2]
            if (b1 & 0xC0) != 0x80 or (b2 & 0xC0) != 0x80:
                return False
            if b0 == 0xE0 and b1 < 0xA0:
                return False
            if b0 == 0xED and b1 > 0x9F:
                return False
            i += 3
            continue
        if b0 >= 0xF0 and b0 <= 0xF4:
            if i + 3 >= n:
                return False
            var b1 = ptr[unsafe_offset=i + 1]
            var b2 = ptr[unsafe_offset=i + 2]
            var b3 = ptr[unsafe_offset=i + 3]
            if (
                (b1 & 0xC0) != 0x80
                or (b2 & 0xC0) != 0x80
                or (b3 & 0xC0) != 0x80
            ):
                return False
            if b0 == 0xF0 and b1 < 0x90:
                return False
            if b0 == 0xF4 and b1 > 0x8F:
                return False
            i += 4
            continue
        return False
    return True


def memchr(data: Span[UInt8, _], needle: UInt8) -> Int:
    """SIMD byte scan returning the first index of `needle` in `data`, or `-1` (0 allocs).
    """
    var n = len(data)
    if n == 0:
        return -1
    var ptr = data.unsafe_ptr()
    comptime w = _BYTE_SIMD_WIDTH
    var target = SIMD[DType.uint8, w](needle)
    var i = 0
    while i + w <= n:
        var chunk = ptr.unsafe_load[width=w](i)
        var mask = pack_bits(chunk.eq(target))
        if mask != 0:
            return i + Int(count_trailing_zeros(mask))
        i += w
    while i < n:
        if ptr[unsafe_offset=i] == needle:
            return i
        i += 1
    return -1


def memrchr(data: Span[UInt8, _], needle: UInt8) -> Int:
    """SIMD reverse byte scan returning the last index of `needle` in `data`, or `-1` (0 allocs).
    """
    var n = len(data)
    if n == 0:
        return -1
    var ptr = data.unsafe_ptr()
    comptime w = _BYTE_SIMD_WIDTH
    var target = SIMD[DType.uint8, w](needle)
    var i = n
    while i >= w:
        i -= w
        var chunk = ptr.unsafe_load[width=w](i)
        var mask = pack_bits(chunk.eq(target))
        if mask != 0:
            return i + (w - 1 - Int(count_leading_zeros(mask)))
    while i > 0:
        i -= 1
        if ptr[unsafe_offset=i] == needle:
            return i
    return -1


def find_crlf(data: Span[UInt8, _]) -> Int:
    """SIMD scan returning the first index of `\\r\\n` in `data`, or `-1` (0 allocs).
    """
    var n = len(data)
    if n < 2:
        return -1
    var ptr = data.unsafe_ptr()
    comptime w = _BYTE_SIMD_WIDTH
    var cr_v = SIMD[DType.uint8, w](UInt8(13))
    var lf_v = SIMD[DType.uint8, w](UInt8(10))
    var limit = n - 1
    var i = 0
    while i + w <= limit:
        var c0 = ptr.unsafe_load[width=w](i)
        var c1 = ptr.unsafe_load[width=w](i + 1)
        var mask = pack_bits(c0.eq(cr_v) & c1.eq(lf_v))
        if mask != 0:
            return i + Int(count_trailing_zeros(mask))
        i += w
    while i < limit:
        if ptr[unsafe_offset=i] == UInt8(13) and ptr[
            unsafe_offset=i + 1
        ] == UInt8(10):
            return i
        i += 1
    return -1


def find_crlf_crlf(data: Span[UInt8, _]) -> Int:
    """SIMD scan returning the first index of `\\r\\n\\r\\n` in `data`, or `-1` (0 allocs).
    """
    var n = len(data)
    if n < 4:
        return -1
    var ptr = data.unsafe_ptr()
    comptime w = _BYTE_SIMD_WIDTH
    var cr_v = SIMD[DType.uint8, w](UInt8(13))
    var lf_v = SIMD[DType.uint8, w](UInt8(10))
    var limit = n - 3
    var i = 0
    while i + w <= limit:
        var c0 = ptr.unsafe_load[width=w](i)
        var c1 = ptr.unsafe_load[width=w](i + 1)
        var mask0 = pack_bits(c0.eq(cr_v) & c1.eq(lf_v))
        if mask0 != 0:
            var c2 = ptr.unsafe_load[width=w](i + 2)
            var c3 = ptr.unsafe_load[width=w](i + 3)
            var mask = mask0 & pack_bits(c2.eq(cr_v) & c3.eq(lf_v))
            if mask != 0:
                return i + Int(count_trailing_zeros(mask))
        i += w
    while i < limit:
        if (
            ptr[unsafe_offset=i] == UInt8(13)
            and ptr[unsafe_offset=i + 1] == UInt8(10)
            and ptr[unsafe_offset=i + 2] == UInt8(13)
            and ptr[unsafe_offset=i + 3] == UInt8(10)
        ):
            return i
        i += 1
    return -1


def find_subslice(haystack: Span[UInt8, _], needle: Span[UInt8, _]) -> Int:
    """SIMD-accelerated substring search returning the first index of `needle`
    in `haystack`, or `-1` (returns `0` when `needle` is empty; 0 allocs).
    """
    var nlen = len(needle)
    if nlen == 0:
        return 0
    var hlen = len(haystack)
    if nlen > hlen:
        return -1
    var nptr = needle.unsafe_ptr()
    if nlen == 1:
        return memchr(haystack, nptr[unsafe_offset=0])
    var hptr = haystack.unsafe_ptr()
    var first_b = nptr[unsafe_offset=0]
    var last_b = nptr[unsafe_offset=nlen - 1]
    var limit = hlen - nlen + 1
    comptime w = _BYTE_SIMD_WIDTH
    var first_v = SIMD[DType.uint8, w](first_b)
    var last_v = SIMD[DType.uint8, w](last_b)
    var i = 0
    while i + w <= limit:
        var c_first = hptr.unsafe_load[width=w](i)
        var c_last = hptr.unsafe_load[width=w](i + nlen - 1)
        var mask = pack_bits(c_first.eq(first_v) & c_last.eq(last_v))
        while mask != 0:
            var pos = i + Int(count_trailing_zeros(mask))
            if (
                nlen == 2
                or unsafe_memcmp(
                    hptr.unsafe_offset(pos + 1),
                    nptr.unsafe_offset(1),
                    nlen - 2,
                )
                == 0
            ):
                return pos
            mask &= mask - 1
        i += w
    while i < limit:
        if (
            hptr[unsafe_offset=i] == first_b
            and hptr[unsafe_offset=i + nlen - 1] == last_b
        ):
            if (
                nlen == 2
                or unsafe_memcmp(
                    hptr.unsafe_offset(i + 1),
                    nptr.unsafe_offset(1),
                    nlen - 2,
                )
                == 0
            ):
                return i
        i += 1
    return -1


def ascii_to_lower(src: Span[UInt8, _], dst: Span[mut=True, UInt8, _]):
    """Branchless SIMD ASCII uppercase -> lowercase copy from `src` into `dst` (0 allocs).
    """
    debug_assert(len(dst) >= len(src), "ascii_to_lower: dst shorter than src")
    var n = len(src) if len(src) <= len(dst) else len(dst)
    if n == 0:
        return
    var sp = src.unsafe_ptr()
    var dp = dst.unsafe_ptr()
    comptime w = _BYTE_SIMD_WIDTH
    var lo = SIMD[DType.uint8, w](UInt8(65))
    var hi = SIMD[DType.uint8, w](UInt8(90))
    var delta = SIMD[DType.uint8, w](UInt8(32))
    var i = 0
    while i + w <= n:
        var v = sp.unsafe_load[width=w](i)
        var is_upper = v.ge(lo) & v.le(hi)
        dp.unsafe_store(i, is_upper.select(v + delta, v))
        i += w
    while i < n:
        var b = sp[unsafe_offset=i]
        dp[unsafe_offset=i] = (
            b + UInt8(32) if (b >= UInt8(65) and b <= UInt8(90)) else b
        )
        i += 1


def ascii_to_lower_in_place(buf: Span[mut=True, UInt8, _]):
    """Branchless SIMD ASCII uppercase -> lowercase conversion in-place (0 allocs).
    """
    var n = len(buf)
    if n == 0:
        return
    var p = buf.unsafe_ptr()
    comptime w = _BYTE_SIMD_WIDTH
    var lo = SIMD[DType.uint8, w](UInt8(65))
    var hi = SIMD[DType.uint8, w](UInt8(90))
    var delta = SIMD[DType.uint8, w](UInt8(32))
    var i = 0
    while i + w <= n:
        var v = p.unsafe_load[width=w](i)
        var is_upper = v.ge(lo) & v.le(hi)
        p.unsafe_store(i, is_upper.select(v + delta, v))
        i += w
    while i < n:
        var b = p[unsafe_offset=i]
        if b >= UInt8(65) and b <= UInt8(90):
            p[unsafe_offset=i] = b + UInt8(32)
        i += 1
