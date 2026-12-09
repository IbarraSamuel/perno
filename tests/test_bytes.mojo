"""Comprehensive unit & `alloc_spy == 0` tests for `perno.bytes`."""

from std.collections import Array, Dict, List, Span
from std.ffi import OwnedDLHandle
from std.hash import hash
from std.memory import ImmPointer, MutPointer, Pointer
from std.sys.info import size_of
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from perno.bytes import (
    BufChain,
    Bytes,
    BytesBatch,
    BytesMut,
    BytesSlabPool,
    ascii_to_lower,
    ascii_to_lower_in_place,
    find_crlf,
    find_crlf_crlf,
    find_subslice,
    memchr,
    memrchr,
    validate_utf8,
)
from perno.core.traits import Send
from perno.sys.socket import iovec
from tests.support.alloc_spy_guard import assert_alloc_spy_required


def _assert_send[T: Send]():
    pass


def _write_generic[W: Writer](mut w: W, label: StringSpan, n: Int):
    w.write(label, "=", n)


def _assert_imm_ptr(p: ImmPointer[UInt8, ImmUntrackedOrigin]) -> Bool:
    _ = p
    return True


def _make_bytes_from_list(xs: List[UInt8]) -> Bytes:
    return Bytes.copy_from(Span(xs))


def test_bytes_imm_pointer_traits_and_size() raises:
    """P0: `Bytes` stays 24B, `Send`, `Hashable`, and `unsafe_ptr()` is `ImmPointer`.
    """
    assert_equal(size_of[Bytes](), 24)
    _assert_send[Bytes]()
    _assert_send[BytesMut]()
    _assert_send[BytesBatch]()
    _assert_send[BytesSlabPool]()
    _assert_send[BufChain]()

    var st = Bytes.from_static("immutable static payload")
    assert_true(_assert_imm_ptr(st.unsafe_ptr()))
    assert_true(st.is_static())
    assert_equal(st.ref_count(), 0)
    assert_equal(len(st), 24)

    var empty_st = Bytes.from_static("")
    assert_true(empty_st.is_empty())
    assert_true(empty_st.is_static())
    assert_equal(empty_st.ref_count(), 0)

    var owned = Bytes.copy_from("heap payload")
    assert_true(_assert_imm_ptr(owned.unsafe_ptr()))
    assert_false(owned.is_static())
    assert_equal(owned.ref_count(), 1)
    assert_true(owned.is_unique())


def test_bytes_empty_slice_releases_slab() raises:
    """P0: 0-length `slice`, `advance`, `truncate`, `split_to`, `split_off` never pin slabs.
    """
    var slab = BytesMut(capacity=65536)
    slab.extend("0123456789abcdef")
    var b = slab.split_to(16).freeze()
    assert_equal(b.ref_count(), 2)  # slab + b
    assert_false(slab.reclaim_if_unique())

    # 1. slice() empty ranges never retain `_block`.
    var e1 = b.slice(0, 0)
    var e2 = b.slice(5, 5)
    var e3 = b.slice(10, 4)
    var e4 = b.slice(100, 200)
    assert_true(e1.is_empty() and e1.ref_count() == 0 and e1.is_static())
    assert_true(e2.is_empty() and e2.ref_count() == 0 and e2.is_static())
    assert_true(e3.is_empty() and e3.ref_count() == 0 and e3.is_static())
    assert_true(e4.is_empty() and e4.ref_count() == 0 and e4.is_static())
    assert_equal(b.ref_count(), 2)

    # 2. advance(len) releases `_block`.
    var b2 = b.copy()
    assert_equal(b.ref_count(), 3)
    b2.advance(16)
    assert_true(b2.is_empty())
    assert_equal(b2.ref_count(), 0)
    assert_equal(b.ref_count(), 2)

    # 3. truncate(0) / truncate(-5) release `_block`.
    var b3 = b.copy()
    assert_equal(b.ref_count(), 3)
    b3.truncate(0)
    assert_true(b3.is_empty())
    assert_equal(b3.ref_count(), 0)
    assert_equal(b.ref_count(), 2)

    var b3_neg = b.copy()
    b3_neg.truncate(-99)
    assert_true(b3_neg.is_empty())
    assert_equal(b3_neg.ref_count(), 0)
    assert_equal(b.ref_count(), 2)

    # 4. split_to(0) and split_to(len) release empty side cleanly.
    var b4 = b.copy()
    assert_equal(b.ref_count(), 3)
    var h0 = b4.split_to(0)
    assert_true(h0.is_empty() and h0.ref_count() == 0)
    assert_equal(b.ref_count(), 3)
    var h_all = b4.split_to(len(b4))
    assert_true(b4.is_empty() and b4.ref_count() == 0)
    assert_equal(h_all, Bytes.from_static("0123456789abcdef"))
    assert_equal(b.ref_count(), 3)
    _ = h_all^
    assert_equal(b.ref_count(), 2)

    # 5. split_off(len) and split_off(0) release empty side cleanly.
    var b5 = b.copy()
    assert_equal(b.ref_count(), 3)
    var t0 = b5.split_off(len(b5))
    assert_true(t0.is_empty() and t0.ref_count() == 0)
    assert_equal(b.ref_count(), 3)
    var t_all = b5.split_off(0)
    assert_true(b5.is_empty() and b5.ref_count() == 0)
    assert_equal(t_all, Bytes.from_static("0123456789abcdef"))
    assert_equal(b.ref_count(), 3)
    _ = t_all^
    assert_equal(b.ref_count(), 2)

    # 6. Advancing the last `Bytes` to 0 unpins the 64 KiB slab while `b` stays in scope!
    b.advance(16)
    assert_true(b.is_empty())
    assert_equal(b.ref_count(), 0)
    assert_true(slab.reclaim_if_unique())
    assert_equal(slab.capacity(), 65536)
    _ = b
    _ = e1
    _ = e2
    _ = e3
    _ = e4


def test_bytes_try_mut_and_try_into_mut() raises:
    """P1: `Bytes.try_mut()` & `try_into_mut()` recover unique ownership in O(1).
    """
    # Static and empty return None and leave `self` untouched.
    var st = Bytes.from_static("static")
    assert_false(Bool(st.try_mut()))
    assert_equal(st, Bytes.from_static("static"))

    var empty = Bytes()
    assert_false(Bool(empty.try_mut()))

    # Shared returns None and leaves `self` untouched.
    var shared1 = Bytes.copy_from("shared data")
    var shared2 = shared1.copy()
    assert_false(Bool(shared1.try_mut()))
    assert_equal(shared1, Bytes.from_static("shared data"))
    assert_equal(shared1.ref_count(), 2)

    # Consuming try_into_mut on shared returns None and drops its reference.
    var fail_into = shared2^.try_into_mut()
    assert_false(Bool(fail_into))
    assert_equal(shared1.ref_count(), 1)
    assert_true(shared1.is_unique())

    # Unique Bytes with front offset recovers full remaining block capacity.
    var bm0 = BytesMut(capacity=128)
    var orig_blk = bm0._block
    bm0.extend("0123456789abcdefHELLO")
    bm0.advance(16)
    var uniq = bm0^.freeze()
    assert_true(uniq.is_unique())
    assert_equal(uniq, Bytes.from_static("HELLO"))

    var maybe_bm = uniq.try_mut()
    assert_true(Bool(maybe_bm))
    assert_true(uniq.is_empty())
    assert_equal(uniq.ref_count(), 0)
    if case .some(var bm) = maybe_bm^:
        assert_equal(bm._block, orig_blk)
        assert_equal(len(bm), 5)
        assert_equal(bm.capacity(), 128 - 16)
        bm.extend(" WORLD")
        assert_true(bm.reclaim_if_unique())
        assert_equal(bm.capacity(), 128)
        assert_equal(bm._block, orig_blk)
        var b_again = bm^.freeze()
        assert_equal(b_again, Bytes.from_static("HELLO WORLD"))
        # Consuming try_into_mut on unique succeeds with zero copy.
        var maybe_bm2 = b_again^.try_into_mut()
        assert_true(Bool(maybe_bm2))
        if case .some(var bm2) = maybe_bm2^:
            assert_equal(bm2._block, orig_blk)
            assert_equal(bm2.capacity(), 128)
            assert_equal(bm2^.freeze(), Bytes.from_static("HELLO WORLD"))


def test_bytes_hashable_fast_eq_and_to_list() raises:
    """P1: `Bytes: Hashable`, fast `unsafe_memcmp` `__eq__`, and `unsafe_memcpy` `to_list()`.
    """
    # Equality across sizes (0..256) and mismatch positions.
    assert_equal(Bytes(), Bytes.from_static(""))
    assert_equal(Bytes.from_static("abc"), Bytes.copy_from("abc"))
    assert_true(Bytes.from_static("abc") != Bytes.from_static("abd"))
    assert_true(Bytes.from_static("abc") != Bytes.from_static("ab"))

    var a_mut = BytesMut(capacity=256)
    var b_mut = BytesMut(capacity=256)
    for i in range(256):
        a_mut.push(UInt8(i))
        b_mut.push(UInt8(i))
    var a_bytes = a_mut^.freeze()
    var b_bytes = b_mut^.freeze()
    assert_equal(a_bytes, b_bytes)
    assert_equal(a_bytes, a_bytes.copy())  # same-pointer O(1) fast path

    # Differ at first, middle, last byte.
    for diff_pos in [0, 1, 15, 16, 63, 127, 255]:
        var c_mut = BytesMut(capacity=256)
        for i in range(256):
            c_mut.push(UInt8(i ^ (1 if i == diff_pos else 0)))
        var c_bytes = c_mut^.freeze()
        assert_true(a_bytes != c_bytes)

    # Hashable: identical bytes hash identically regardless of storage origin.
    var h_static = Bytes.from_static("content-type")
    var h_heap = Bytes.copy_from("content-type")
    var h_slice = Bytes.copy_from("xxxcontent-typeyyy").slice(3, 15)
    assert_equal(hash(h_static), hash(h_heap))
    assert_equal(hash(h_static), hash(h_slice))
    assert_equal(hash(Bytes()), hash(Bytes.from_static("")))

    # Dict[Bytes, Int] key interoperability between static, heap, and sliced Bytes.
    var d = Dict[Bytes, Int]()
    d[h_static.copy()] = 100
    d[Bytes.copy_from("host")] = 200
    assert_equal(d[h_heap], 100)
    assert_equal(d[h_slice], 100)
    assert_equal(d[Bytes.from_static("host")], 200)
    d[h_slice.copy()] = 300
    assert_equal(d[h_static], 300)

    # Fast to_list().
    var empty_list = Bytes().to_list()
    assert_equal(len(empty_list), 0)
    var full_list = a_bytes.to_list()
    assert_equal(len(full_list), 256)
    for i in range(256):
        assert_equal(full_list[i], UInt8(i))


def test_bytes_mut_writer_spare_span_and_reclaim() raises:
    """P1: `BytesMut: Writer`, `writable_spare_span`, `commit_written`, `reclaim_if_unique`, `memmove`.
    """
    var bm = BytesMut(capacity=64)
    bm.write_string("GET ")
    bm.write("/items/", 42, " HTTP/1.1")
    var crlf_arr: Array[UInt8, 2] = [UInt8(13), UInt8(10)]
    bm.write_bytes(Span(crlf_arr))
    _write_generic(bm, " k", 7)
    assert_equal(
        bm.as_span(),
        Bytes.from_static("GET /items/42 HTTP/1.1\r\n k=7").as_span(),
    )

    # Writable conformance still works cleanly alongside Writer.
    assert_true(String(bm).byte_length() > 0)

    # writable_spare_span + commit_written from empty default BytesMut.
    var empty_bm = BytesMut()
    var sp0 = empty_bm.writable_spare_span(32)
    assert_true(len(sp0) >= 32)
    for i in range(10):
        sp0[i] = UInt8(ord("a") + i)
    empty_bm.commit_written(10)
    assert_equal(len(empty_bm), 10)
    assert_equal(empty_bm.as_span(), Bytes.from_static("abcdefghij").as_span())

    # Overlapping unsafe_memmove compaction in reclaim_if_unique() and _grow().
    var ov = BytesMut(capacity=64)
    var ov_blk = ov._block
    for i in range(50):
        ov.push(UInt8(i))
    ov.advance(10)  # 40 live bytes at offset 10 -> overlaps [0..40) on memmove!
    assert_equal(len(ov), 40)
    assert_equal(ov.capacity(), 54)
    assert_true(ov.reclaim_if_unique())
    assert_equal(ov._block, ov_blk)
    assert_equal(ov.capacity(), 64)
    assert_equal(len(ov), 40)
    for i in range(40):
        assert_equal(ov[i], UInt8(i + 10))

    # Same overlapping memmove path triggered inside _grow().
    ov.advance(12)  # 28 live bytes at offset 12, cap=52, spare=24
    ov.reserve(30)  # need 58 <= 64 -> reclaims in-place via unsafe_memmove!
    assert_equal(ov._block, ov_blk)
    assert_equal(ov.capacity(), 64)
    assert_equal(len(ov), 28)
    for i in range(28):
        assert_equal(ov[i], UInt8(i + 22))

    # Shared block cannot reclaim until sibling handle drops.
    var held = ov.split_to(8).freeze()
    assert_false(ov.reclaim_if_unique())
    _ = held^
    assert_true(ov.reclaim_if_unique())
    assert_equal(ov.capacity(), 64)


def test_bytes_batch_and_lifetime_safety() raises:
    """P1: `BytesBatch` single-atomic creation, zero-atomic slicing, overflow fallback, UAF safety.
    """
    # 1. BytesMut.split_to_batch() normal + empty slices + unused ref release.
    var bm = BytesMut(capacity=256)
    var blk = bm._block
    bm.extend("GET /hello HTTP/1.1\r\nHost: perno.dev\r\n\r\nTAIL")
    var batch = bm.split_to_batch(40, 6)
    assert_equal(len(batch), 40)
    assert_equal(batch.remaining_refs(), 6)
    assert_equal(len(bm), 4)
    assert_equal(bm.as_span(), Bytes.from_static("TAIL").as_span())

    var method = batch.slice(0, 3)
    var path = batch.slice(4, 10)
    var empty_s1 = batch.slice(5, 5)
    var empty_s2 = batch.slice(12, 8)
    assert_equal(batch.remaining_refs(), 4)  # empty slices consumed 0 refs!
    assert_true(empty_s1.is_empty() and empty_s1.ref_count() == 0)
    assert_true(empty_s2.is_empty() and empty_s2.ref_count() == 0)
    assert_equal(method, Bytes.from_static("GET"))
    assert_equal(path, Bytes.from_static("/hello"))

    # Drop batch with 4 unused refs -> refcount drops to 3 (bm + method + path).
    _ = batch^
    assert_equal(method.ref_count(), 3)
    _ = method^
    _ = path^
    assert_true(bm.reclaim_if_unique())
    assert_equal(bm._block, blk)
    assert_equal(bm.capacity(), 256)

    # 2. Exceeding `slice_count` falls back safely to `_block_retain`, AND
    #    dropping originator + all carved slices while `batch` lives is 100% sound (anchor ref).
    var src = Bytes.copy_from("abcdefghij")
    var b2 = src.begin_slice_batch(2)
    assert_equal(b2.remaining_refs(), 2)
    var s1 = b2.slice(0, 3)
    var s2 = b2.slice(3, 6)
    assert_equal(b2.remaining_refs(), 0)
    # Drop `src`, `s1`, `s2` while `b2` is still alive!
    _ = src^
    _ = s1^
    _ = s2^
    # Anchor ref keeps block alive: as_span() and fallback slice() are completely safe!
    assert_equal(b2.as_span(), Bytes.from_static("abcdefghij").as_span())
    var s3 = b2.slice(6, 10)  # fallback `_block_retain`
    assert_equal(s3, Bytes.from_static("ghij"))
    assert_equal(s3.ref_count(), 2)  # b2 anchor + s3
    _ = b2^
    assert_equal(s3.ref_count(), 1)
    assert_equal(s3, Bytes.from_static("ghij"))

    # 3. Static & empty `Bytes.begin_slice_batch` (0 atomics).
    var st = Bytes.from_static("static-batch")
    var sb = st.begin_slice_batch(3)
    assert_equal(len(sb), 12)
    assert_equal(sb.remaining_refs(), 0)
    var st_part = sb.slice(0, 6)
    assert_equal(st_part, Bytes.from_static("static"))
    assert_true(st_part.is_static())
    var eb = Bytes().begin_slice_batch(4)
    assert_equal(len(eb), 0)
    assert_equal(eb.remaining_refs(), 0)
    assert_true(eb.slice(0, 5).is_empty())


def test_bytes_slab_pool() raises:
    """P1: `BytesSlabPool` acquire/release, unique reclaim, capacity cap, pinned skip.
    """
    var def_pool = BytesSlabPool()
    assert_equal(def_pool.slab_size(), 65536)
    assert_equal(def_pool.max_slabs(), 8)
    assert_equal(def_pool.pooled_count(), 0)

    var kw_max = BytesSlabPool(max_slabs=2)
    assert_equal(kw_max.slab_size(), 65536)
    assert_equal(kw_max.max_slabs(), 2)
    var pos_pool = BytesSlabPool(2048, 5)
    assert_equal(pos_pool.slab_size(), 2048)
    assert_equal(pos_pool.max_slabs(), 5)

    var pool = BytesSlabPool(slab_size=4096, max_slabs=3)
    assert_equal(pool.slab_size(), 4096)
    assert_equal(pool.pooled_count(), 0)

    var b1 = pool.acquire()
    assert_equal(b1.capacity(), 4096)
    var blk1 = b1._block
    b1.extend("payload-one")
    var slice1 = b1.split_to(11).freeze()
    # Release while `slice1` still pins `blk1`, then drop `slice1` before re-acquiring.
    pool.release(b1^)
    assert_equal(pool.pooled_count(), 1)
    _ = slice1^
    var b1_reused = pool.acquire(2048)
    assert_equal(pool.pooled_count(), 0)
    assert_equal(b1_reused._block, blk1)
    assert_equal(b1_reused.capacity(), 4096)
    assert_equal(len(b1_reused), 0)

    # Pool skips a pinned exhausted slab to reclaim another pooled slab.
    var b2 = pool.acquire()
    var blk2 = b2._block
    pool.release(b2^)
    b1_reused.extend("x" * 16)
    var pin_all = b1_reused.split_to(16).freeze()
    # Exhaust remaining cap so b1_reused cannot satisfy 4096 while pinned.
    b1_reused.advance(0)
    var pin_rest = b1_reused.split_off(0)
    pool.release(b1_reused^)
    assert_equal(pool.pooled_count(), 2)
    var got = pool.acquire(4096)
    assert_equal(got._block, blk2)
    assert_equal(got.capacity(), 4096)
    _ = pin_all^
    _ = pin_rest^
    pool.release(got^)

    # Oversized acquire preserves smaller pooled slabs.
    var big = pool.acquire(16384)
    assert_true(big.capacity() >= 16384)
    assert_equal(pool.pooled_count(), 2)

    # Cap at max_slabs = 3.
    pool.release(big^)
    assert_equal(pool.pooled_count(), 3)
    var extra = BytesMut(capacity=4096)
    pool.release(extra^)
    assert_equal(pool.pooled_count(), 3)

    pool.clear()
    assert_equal(pool.pooled_count(), 0)


def test_buf_chain_compaction_pop_front_and_iovecs() raises:
    """P0: `BufChain` incremental compaction, move-out `pop_front()`, and `ImmPointer` iovecs.
    """
    # 1. pop_front() moves out without atomic refcount bump and preserves uniqueness.
    var chain = BufChain(capacity=8)
    var u1 = Bytes.copy_from("first-seg")
    var u2 = Bytes.copy_from("second-seg")
    assert_true(u1.is_unique())
    chain.push(u1^)
    chain.push(u2^)
    assert_equal(chain.segment_count(), 2)
    assert_equal(len(chain), 19)

    var popped = chain.pop_front()
    assert_true(Bool(popped))
    if case .some(var p1) = popped^:
        assert_equal(p1, Bytes.from_static("first-seg"))
        assert_true(p1.is_unique())
        assert_equal(p1.ref_count(), 1)
    assert_equal(chain.segment_count(), 1)
    assert_equal(len(chain), 10)

    # Verify fill_iovecs with ImmPointer-backed Bytes.
    var iovs = Array[iovec, 4]()
    var n_iov = chain.fill_iovecs(
        iovs.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), 4
    )
    assert_equal(n_iov, 1)
    assert_equal(Int(iovs[0].iov_len), 10)
    chain.clear()

    # 2. Backpressured streaming `advance()` NEVER drains to 0, yet `_segs` stays bounded!
    var stream_adv = BufChain(capacity=16)
    stream_adv.push(Bytes.from_static("seed0"))
    stream_adv.push(Bytes.from_static("seed1"))
    for step in range(4000):
        var seg = Bytes.from_static("ABCD") if (
            step % 2 == 0
        ) else Bytes.from_static("WXYZ")
        stream_adv.push(seg^)
        # Advance 2 + 2 bytes across boundaries while never reaching empty!
        stream_adv.advance(2)
        stream_adv.advance(2)
        assert_true(len(stream_adv) > 0)
        assert_true(len(stream_adv._segs) <= 64)
        assert_true(stream_adv._segs.capacity() <= 64)
    # Verify exact remaining tail bytes: last 3 segs are WXYZ + ABCD + WXYZ -> last 10 bytes = "YZABCDWXYZ".
    assert_equal(len(stream_adv), 10)
    assert_equal(stream_adv.to_bytes(), Bytes.from_static("YZABCDWXYZ"))

    # 3. Backpressured streaming `pop_front()` NEVER drains to 0, yet `_segs` stays bounded!
    var stream_pop = BufChain(capacity=16)
    var s0 = Bytes.copy_from("0000")
    var s1 = Bytes.copy_from("1111")
    var s2 = Bytes.copy_from("2222")
    stream_pop.push(s0^)
    stream_pop.push(s1^)
    stream_pop.push(s2^)
    for step in range(4000):
        var tag = Bytes.from_static("EVEN") if (
            step % 2 == 0
        ) else Bytes.from_static("ODDD")
        stream_pop.push(tag^)
        var out = stream_pop.pop_front()
        assert_true(Bool(out))
        if case .some(var seg) = out^:
            assert_equal(len(seg), 4)
            if step == 0:
                assert_equal(seg, Bytes.from_static("0000"))
            elif step == 1:
                assert_equal(seg, Bytes.from_static("1111"))
            elif step == 2:
                assert_equal(seg, Bytes.from_static("2222"))
            elif step % 2 == 1:
                assert_equal(seg, Bytes.from_static("EVEN"))
            else:
                assert_equal(seg, Bytes.from_static("ODDD"))
        assert_equal(stream_pop.segment_count(), 3)
        assert_true(len(stream_pop._segs) <= 64)
        assert_true(stream_pop._segs.capacity() <= 64)


def _check_utf8_at_offsets(seq: List[UInt8], expected: Bool) raises:
    for prefix_len in [0, 1, 14, 15, 16, 17, 31, 32, 62, 63, 64, 65, 70]:
        var buf = List[UInt8](capacity=prefix_len + len(seq) + 17)
        for _ in range(prefix_len):
            buf.append(UInt8(ord("a")))
        for j in range(len(seq)):
            buf.append(seq[j])
        if expected:
            # Also add trailing ASCII so SIMD resumes after multi-byte sequences!
            for _ in range(17):
                buf.append(UInt8(ord("z")))
        assert_equal(
            validate_utf8(Span(buf)),
            expected,
            String(t"validate_utf8 mismatch at prefix_len={prefix_len}"),
        )


def test_validate_utf8_rfc3629() raises:
    """P1: Portable 64B/16B SIMD ASCII fast-skip + strict RFC 3629 validation.
    """
    # Pure ASCII across all lengths including 16B/64B boundaries.
    assert_true(validate_utf8(Span[UInt8, ImmStaticOrigin]()))
    for n in [0, 1, 7, 15, 16, 17, 31, 32, 63, 64, 65, 127, 128, 129, 257]:
        var ascii_buf = List[UInt8](capacity=n)
        for i in range(n):
            ascii_buf.append(UInt8(i % 128))
        assert_true(validate_utf8(Span(ascii_buf)))

    # Valid boundary code points at every SIMD alignment offset.
    _check_utf8_at_offsets([UInt8(0xC2), UInt8(0x80)], True)  # U+0080
    _check_utf8_at_offsets([UInt8(0xDF), UInt8(0xBF)], True)  # U+07FF
    _check_utf8_at_offsets(
        [UInt8(0xE0), UInt8(0xA0), UInt8(0x80)], True
    )  # U+0800
    _check_utf8_at_offsets(
        [UInt8(0xED), UInt8(0x9F), UInt8(0xBF)], True
    )  # U+D7FF
    _check_utf8_at_offsets(
        [UInt8(0xEE), UInt8(0x80), UInt8(0x80)], True
    )  # U+E000
    _check_utf8_at_offsets(
        [UInt8(0xEF), UInt8(0xBF), UInt8(0xBF)], True
    )  # U+FFFF
    _check_utf8_at_offsets(
        [UInt8(0xF0), UInt8(0x90), UInt8(0x80), UInt8(0x80)], True
    )  # U+10000
    _check_utf8_at_offsets(
        [UInt8(0xF4), UInt8(0x8F), UInt8(0xBF), UInt8(0xBF)], True
    )  # U+10FFFF

    # Invalid: bare continuations.
    _check_utf8_at_offsets([UInt8(0x80)], False)
    _check_utf8_at_offsets([UInt8(0xBF)], False)
    # Invalid: 2-byte overlongs.
    _check_utf8_at_offsets([UInt8(0xC0), UInt8(0x80)], False)
    _check_utf8_at_offsets([UInt8(0xC1), UInt8(0xBF)], False)
    # Invalid: 3-byte overlongs.
    _check_utf8_at_offsets([UInt8(0xE0), UInt8(0x80), UInt8(0x80)], False)
    _check_utf8_at_offsets([UInt8(0xE0), UInt8(0x9F), UInt8(0xBF)], False)
    # Invalid: UTF-16 surrogates (U+D800..U+DFFF).
    _check_utf8_at_offsets([UInt8(0xED), UInt8(0xA0), UInt8(0x80)], False)
    _check_utf8_at_offsets([UInt8(0xED), UInt8(0xAD), UInt8(0xBF)], False)
    _check_utf8_at_offsets([UInt8(0xED), UInt8(0xBF), UInt8(0xBF)], False)
    # Invalid: 4-byte overlongs.
    _check_utf8_at_offsets(
        [UInt8(0xF0), UInt8(0x80), UInt8(0x80), UInt8(0x80)], False
    )
    _check_utf8_at_offsets(
        [UInt8(0xF0), UInt8(0x8F), UInt8(0xBF), UInt8(0xBF)], False
    )
    # Invalid: > U+10FFFF and 0xF5..0xFF.
    _check_utf8_at_offsets(
        [UInt8(0xF4), UInt8(0x90), UInt8(0x80), UInt8(0x80)], False
    )
    _check_utf8_at_offsets(
        [UInt8(0xF5), UInt8(0x80), UInt8(0x80), UInt8(0x80)], False
    )
    _check_utf8_at_offsets([UInt8(0xFE)], False)
    _check_utf8_at_offsets([UInt8(0xFF)], False)
    # Invalid: truncated sequences.
    _check_utf8_at_offsets([UInt8(0xC2)], False)
    _check_utf8_at_offsets([UInt8(0xE1), UInt8(0x80)], False)
    _check_utf8_at_offsets([UInt8(0xF0), UInt8(0x90), UInt8(0x80)], False)
    # Invalid: bad continuation bytes.
    _check_utf8_at_offsets([UInt8(0xC2), UInt8(0x20)], False)
    _check_utf8_at_offsets([UInt8(0xE1), UInt8(0x20), UInt8(0x80)], False)
    _check_utf8_at_offsets([UInt8(0xE1), UInt8(0x80), UInt8(0x20)], False)
    _check_utf8_at_offsets(
        [UInt8(0xF1), UInt8(0x20), UInt8(0x80), UInt8(0x80)], False
    )
    _check_utf8_at_offsets(
        [UInt8(0xF1), UInt8(0x80), UInt8(0x20), UInt8(0x80)], False
    )
    _check_utf8_at_offsets(
        [UInt8(0xF1), UInt8(0x80), UInt8(0x80), UInt8(0x20)], False
    )


def test_simd_byte_scanners() raises:
    """P1: `memchr`, `memrchr`, `find_crlf`, `find_crlf_crlf`, `find_subslice`, `ascii_to_lower*`.
    """
    # 1. memchr / memrchr at every position across lengths 0..75.
    var empty_b = Bytes()
    assert_equal(memchr(empty_b.as_span(), UInt8(ord("x"))), -1)
    assert_equal(memrchr(empty_b.as_span(), UInt8(ord("x"))), -1)

    for n in [1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 73]:
        var buf = List[UInt8](length=n, fill=UInt8(ord(".")))
        assert_equal(memchr(Span(buf), UInt8(ord("X"))), -1)
        assert_equal(memrchr(Span(buf), UInt8(ord("X"))), -1)
        for pos in range(n):
            buf[pos] = UInt8(ord("X"))
            assert_equal(memchr(Span(buf), UInt8(ord("X"))), pos)
            assert_equal(memrchr(Span(buf), UInt8(ord("X"))), pos)
            buf[pos] = UInt8(ord("."))
        # Multiple hits: memchr -> first, memrchr -> last.
        if n >= 2:
            buf[0] = UInt8(ord("Z"))
            buf[n - 1] = UInt8(ord("Z"))
            assert_equal(memchr(Span(buf), UInt8(ord("Z"))), 0)
            assert_equal(memrchr(Span(buf), UInt8(ord("Z"))), n - 1)
        if n >= 20:
            buf[3] = UInt8(ord("Q"))
            buf[18] = UInt8(ord("Q"))
            assert_equal(memchr(Span(buf), UInt8(ord("Q"))), 3)
            assert_equal(memrchr(Span(buf), UInt8(ord("Q"))), 18)

    # 2. find_crlf at every offset 0..70 plus decoys.
    assert_equal(find_crlf(Bytes.from_static("").as_span()), -1)
    assert_equal(find_crlf(Bytes.from_static("\r").as_span()), -1)
    assert_equal(find_crlf(Bytes.from_static("\n\r").as_span()), -1)
    assert_equal(find_crlf(Bytes.from_static("\r\r\n").as_span()), 1)
    for pos in range(70):
        var buf = List[UInt8](length=pos + 5, fill=UInt8(ord("A")))
        if pos > 0:
            buf[pos - 1] = UInt8(13)  # decoy \r right before \r\n
        buf[pos] = UInt8(13)
        buf[pos + 1] = UInt8(10)
        assert_equal(find_crlf(Span(buf)), pos)

    # 3. find_crlf_crlf at every offset 0..70 plus decoys.
    assert_equal(find_crlf_crlf(Bytes.from_static("").as_span()), -1)
    assert_equal(find_crlf_crlf(Bytes.from_static("\r\n\r").as_span()), -1)
    assert_equal(
        find_crlf_crlf(Bytes.from_static("\r\n\r\r\n\r\n").as_span()), 3
    )
    for pos in range(70):
        var buf = List[UInt8](length=pos + 8, fill=UInt8(ord("H")))
        if pos >= 3:
            buf[pos - 3] = UInt8(13)
            buf[pos - 2] = UInt8(10)
        buf[pos] = UInt8(13)
        buf[pos + 1] = UInt8(10)
        buf[pos + 2] = UInt8(13)
        buf[pos + 3] = UInt8(10)
        assert_equal(find_crlf_crlf(Span(buf)), pos)

    # 4. find_subslice: empty, 1B, 2B, long multipart boundary, false positives.
    assert_equal(
        find_subslice(
            Bytes.from_static("abc").as_span(), Bytes.from_static("").as_span()
        ),
        0,
    )
    assert_equal(
        find_subslice(
            Bytes.from_static("").as_span(), Bytes.from_static("").as_span()
        ),
        0,
    )
    assert_equal(
        find_subslice(
            Bytes.from_static("ab").as_span(),
            Bytes.from_static("abc").as_span(),
        ),
        -1,
    )
    assert_equal(
        find_subslice(
            Bytes.from_static("abXXabYYabZZab").as_span(),
            Bytes.from_static("abZZab").as_span(),
        ),
        8,
    )
    assert_equal(
        find_subslice(
            Bytes.from_static("0123456789abcdefXY").as_span(),
            Bytes.from_static("XY").as_span(),
        ),
        16,
    )
    var boundary = Bytes.from_static("\r\n--WebKitFormBoundary7MA4YWxkTrZu0gW")
    for pos in [0, 1, 15, 16, 17, 31, 32, 63, 64, 65]:
        var hay = BytesMut(capacity=pos + len(boundary) + 32)
        for _ in range(pos):
            hay.push(UInt8(ord("-")))
        hay.extend(boundary)
        hay.extend("\r\nContent-Disposition: form-data")
        assert_equal(find_subslice(hay.as_span(), boundary.as_span()), pos)

    # 5. ascii_to_lower & ascii_to_lower_in_place over all 256 byte values & odd lengths.
    var all_bytes = List[UInt8](capacity=256)
    for b in range(256):
        all_bytes.append(UInt8(b))
    var dst_bytes = List[UInt8](length=256, fill=UInt8(0))
    ascii_to_lower(Span(all_bytes), Span(dst_bytes))
    for b in range(256):
        var exp = UInt8(b + 32) if (b >= 65 and b <= 90) else UInt8(b)
        assert_equal(dst_bytes[b], exp)

    ascii_to_lower_in_place(Span(all_bytes))
    for b in range(256):
        var exp = UInt8(b + 32) if (b >= 65 and b <= 90) else UInt8(b)
        assert_equal(all_bytes[b], exp)

    # Odd lengths around SIMD width boundaries.
    for n in [0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65]:
        var src = List[UInt8](capacity=n)
        var dst = List[UInt8](length=n, fill=UInt8(0))
        for i in range(n):
            src.append(UInt8(ord("A") + (i % 26)))
        ascii_to_lower(Span(src), Span(dst))
        ascii_to_lower_in_place(Span(src))
        for i in range(n):
            var exp = UInt8(ord("a") + (i % 26))
            assert_equal(dst[i], exp)
            assert_equal(src[i], exp)


def _reset_spy(dl: OwnedDLHandle, thread_spy: Bool, spy_active: Bool) raises:
    if spy_active:
        if thread_spy:
            dl.get_function[NoneType]("perno_alloc_spy_thread_reset")()
        else:
            dl.get_function[NoneType]("perno_alloc_spy_reset")()


def _read_spy(
    dl: OwnedDLHandle, thread_spy: Bool, spy_active: Bool
) raises -> UInt64:
    if not spy_active:
        return UInt64(0)
    if thread_spy:
        return dl.get_function[UInt64]("perno_alloc_spy_thread_count")()
    return dl.get_function[UInt64]("perno_alloc_spy_count")()


def test_steady_state_alloc_spy_zero() raises:
    """Verifies `alloc_spy == 0` across all steady-state `perno.bytes` hot paths.
    """
    var dl = OwnedDLHandle()
    var thread_spy = dl.check_symbol(
        "perno_alloc_spy_thread_count"
    ) and dl.check_symbol("perno_alloc_spy_thread_reset")
    var spy_active = thread_spy or (
        dl.check_symbol("perno_alloc_spy_count")
        and dl.check_symbol("perno_alloc_spy_reset")
    )
    assert_alloc_spy_required(spy_active)

    # Warm up all buffers / pools BEFORE resetting alloc_spy.
    var batch_slab = BytesMut(capacity=4096)
    var req_line = Bytes.from_static(
        "GET /api/v1/items?limit=50 HTTP/1.1\r\n"
        "Host: api.perno.dev\r\n"
        "User-Agent: perno-bench/1.0\r\n"
        "Accept: application/json\r\n\r\n"
    )

    var pool = BytesSlabPool(slab_size=4096, max_slabs=4)
    var w1 = pool.acquire()
    var w2 = pool.acquire()
    pool.release(w1^)
    pool.release(w2^)

    var chain = BufChain(capacity=32)
    var seg_a = Bytes.copy_from("SEGMENT-AAAA-0123")
    var seg_b = Bytes.copy_from("SEGMENT-BBBB-4567")
    chain.push(seg_a.copy())
    chain.push(seg_b.copy())
    var iovs = Array[iovec, 8]()

    var writer_buf = BytesMut(capacity=1024)
    var try_mut_bytes = Bytes.copy_from("mutable-roundtrip-payload-0123456789")

    var utf8_sample = Bytes.copy_from(
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n\r\nHello \xc3\xa9 "
        "\xe2\x82\xac \xf0\x9f\x9a\x80 boundary=--PART1234--"
    )
    var lower_src = Bytes.from_static(
        "Content-Type: Application/JSON; Charset=UTF-8; X-Custom-Header=VALUE"
    )
    var lower_dst = List[UInt8](length=len(lower_src), fill=UInt8(0))
    var needle = Bytes.from_static("--PART1234--")

    _reset_spy(dl, thread_spy, spy_active)

    # 1. BytesBatch steady-state (split_to_batch + 8 slices + drop + reclaim).
    var acc = 0
    for _ in range(500):
        batch_slab.clear()
        _ = batch_slab.reclaim_if_unique()
        batch_slab.extend(req_line)
        var batch = batch_slab.split_to_batch(len(req_line), 8)
        var s0 = batch.slice(0, 3)
        var s1 = batch.slice(4, 26)
        var s2 = batch.slice(27, 35)
        var s3 = batch.slice(37, 41)
        var s4 = batch.slice(43, 56)
        var s5 = batch.slice(58, 68)
        var s_empty = batch.slice(10, 10)
        acc += (
            len(s0)
            + len(s1)
            + len(s2)
            + len(s3)
            + len(s4)
            + len(s5)
            + len(s_empty)
        )
        _ = batch^
        _ = s0^
        _ = s1^
        _ = s2^
        _ = s3^
        _ = s4^
        _ = s5^
        _ = s_empty^
    assert_equal(
        _read_spy(dl, thread_spy, spy_active),
        UInt64(0),
        "BytesBatch allocated in steady state",
    )

    # 2. BytesSlabPool steady-state acquire/write/freeze/drop/release.
    for _ in range(500):
        var buf = pool.acquire(512)
        buf.write("status=", 200, ";ok=true")
        var frozen = buf.split_to(len(buf)).freeze()
        acc += len(frozen)
        _ = frozen^
        pool.release(buf^)
    assert_equal(
        _read_spy(dl, thread_spy, spy_active),
        UInt64(0),
        "BytesSlabPool allocated in steady state",
    )

    # 3. BufChain streaming advance + pop_front + fill_iovecs with incremental compaction.
    for i in range(500):
        chain.push(seg_a.copy() if i % 2 == 0 else seg_b.copy())
        var n_iov = chain.fill_iovecs(
            iovs.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), 8
        )
        acc += n_iov
        if i % 3 == 0:
            if case .some(var p) = chain.pop_front():
                acc += len(p)
        else:
            chain.advance(7)
            chain.advance(10)
    assert_equal(
        _read_spy(dl, thread_spy, spy_active),
        UInt64(0),
        "BufChain streaming allocated in steady state",
    )

    # 4. BytesMut Writer + writable_spare_span + commit_written + reclaim_if_unique.
    for i in range(500):
        writer_buf.clear()
        _ = writer_buf.reclaim_if_unique()
        writer_buf.write_string("iter=")
        writer_buf.write(i)
        writer_buf.write_bytes(Bytes.from_static(" payload:").as_span())
        var sp = writer_buf.writable_spare_span(16)
        for j in range(8):
            sp[j] = UInt8(ord("0") + j)
        writer_buf.commit_written(8)
        writer_buf.advance(5)
        acc += len(writer_buf)
    assert_equal(
        _read_spy(dl, thread_spy, spy_active),
        UInt64(0),
        "BytesMut Writer/spare-span allocated in steady state",
    )

    # 5. Bytes.try_mut() + __eq__ + hash() steady-state.
    for _ in range(500):
        if case .some(var bm) = try_mut_bytes.try_mut():
            bm[0] = UInt8(ord("M"))
            try_mut_bytes = bm^.freeze()
        if try_mut_bytes == req_line:
            acc += 1
        acc += Int(hash(try_mut_bytes) & UInt64(0xFF))
    assert_equal(
        _read_spy(dl, thread_spy, spy_active),
        UInt64(0),
        "Bytes try_mut/eq/hash allocated in steady state",
    )

    # 6. Portable SIMD validate_utf8 + all byte scanners steady-state.
    var sample_sp = utf8_sample.as_span()
    var lower_src_sp = lower_src.as_span()
    var lower_dst_sp = Span(lower_dst)
    var needle_sp = needle.as_span()
    for _ in range(500):
        if validate_utf8(sample_sp):
            acc += 1
        acc += memchr(sample_sp, UInt8(ord(":")))
        acc += memrchr(sample_sp, UInt8(ord("-")))
        acc += find_crlf(sample_sp)
        acc += find_crlf_crlf(sample_sp)
        acc += find_subslice(sample_sp, needle_sp)
        ascii_to_lower(lower_src_sp, lower_dst_sp)
        ascii_to_lower_in_place(lower_dst_sp)
    assert_equal(
        _read_spy(dl, thread_spy, spy_active),
        UInt64(0),
        "SIMD byte scanners allocated in steady state",
    )
    assert_true(acc > 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
