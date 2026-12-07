"""Cache-tiled, 4x-unrolled, register-fused parallel SIMD execution over Perno's Heartbeat pool.

Provides:
  - `ParSpanStage` / `par_span` (`10.8` 4x unrolled vectorize, `invariant=True` loads,
    128B-aligned split boundaries, coarse fork chunking)
  - Multi-input `ZipSpanStage` / `zip_with` & `axpy` (`4.3`)
  - Register-fused reductions (`simd_sum`, `simd_min`, `simd_max`, `simd_dot`,
    `simd_l2_norm`, `simd_welford_stats`, `simd_variance_welford`),
    inclusive prefix scan (`simd_prefix_sum`, `simd_prefix_sum_inplace`, serial
    & parallel two-pass over `DisjointSpan` / `ComputeCtx` / `Runtime`, `4.3`),
    and SIMD-masked predicated compaction (`filter_span`, `4.3`)
  - SIMD byte-scan kernels (`memchr`, `find_crlf`, `find_crlf_crlf`,
    `ascii_to_lower_inplace`, `4.3`)
"""

from std.algorithm import vectorize
from std.benchmark import keep
from std.collections import Array, ImmSpan, List, MutSpan, Span
from std.math import ceildiv, sqrt
from std.memory import ImmPointer, MutPointer, Pointer
from std.reflection import reflect
from std.sys.info import simd_width_of, size_of

from perno.sched.heartbeat import ComputeCtx, DisjointSpan
from perno.sched.runtime import Runtime
from perno.simd.kernels import (
    AxpySimd,
    BinarySimdKernel,
    FusedSimd,
    SimdKernel,
    simd_binary_width,
    simd_kernel_width,
)


comptime DEFAULT_SIMD_TILE_SIZE: Int = 4096
"""Default elements per cache-resident tile (16 KiB/stream for Float32, 32 KiB for Float64)."""

comptime _SIMD_UNROLL: Int = 4
comptime _CACHE_LINE_BYTES: Int = 128


@inline(.always)
def _align_tile_elems[dt: DType](tile_size: Int) -> Int:
    """Rounds `tile_size` up to a 128B cache-line boundary to avoid cross-core false sharing.
    """
    var base = tile_size if tile_size > 0 else DEFAULT_SIMD_TILE_SIZE
    comptime elem_bytes = size_of[Scalar[dt]]()
    comptime line_elems = (
        _CACHE_LINE_BYTES // elem_bytes if _CACHE_LINE_BYTES > elem_bytes else 1
    )
    return ceildiv(base, line_elems) * line_elems


@inline(.always)
def _coarse_min_chunk(num_tiles: Int, num_p: Int) -> Int:
    """Computes coarse fork chunk size `max(1, num_tiles // (num_p * 8))` (`10.8`).
    """
    var p = num_p if num_p > 0 else 1
    var c = num_tiles // (p * 8)
    return c if c > 1 else 1


# ===-----------------------------------------------------------------------===#
# Single-Tile Register-Fused SIMD Loops (4x Unrolled + `invariant=True`)
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _exec_tile_spans[
    K: SimdKernel
](
    kernel: K,
    in_ptr: ImmPointer[Scalar[K.dtype], ImmUntrackedOrigin],
    out_tile: DisjointSpan[Scalar[K.out_dtype]],
):
    """Executes `kernel` over one cache tile from `in_ptr` into `out_tile`."""
    var n = len(out_tile)
    if n <= 0:
        return
    var local_k = kernel.copy()
    var out_ptr = out_tile.unsafe_ptr()
    comptime simd_w = simd_kernel_width[K]()

    @inline(.always)
    def vec_body[width: Int](idx: Int) {imm local_k, imm in_ptr, imm out_ptr}:
        var v = in_ptr.unsafe_load[width=width, invariant=True](idx)
        out_ptr.unsafe_store(idx, local_k.apply[width](v))

    vectorize[simd_w, unroll_factor=_SIMD_UNROLL](n, vec_body)


@inline(.always)
def _exec_tile_inplace[
    K: SimdKernel
](kernel: K, tile: DisjointSpan[Scalar[K.dtype]]) where K.dtype == K.out_dtype:
    """Executes `kernel` in-place over one cache tile in `tile`."""
    var n = len(tile)
    if n <= 0:
        return
    var local_k = kernel.copy()
    var ptr = tile.unsafe_ptr()
    comptime simd_w = simd_kernel_width[K]()

    @inline(.always)
    def vec_body[width: Int](idx: Int) {imm local_k, imm ptr}:
        var v = ptr.unsafe_load[width=width](idx)
        var out_v = rebind[SIMD[K.dtype, width]](local_k.apply[width](v))
        ptr.unsafe_store(idx, out_v)

    vectorize[simd_w, unroll_factor=_SIMD_UNROLL](n, vec_body)


@inline(.always)
def _exec_binary_tile[
    K: BinarySimdKernel
](
    kernel: K,
    a_ptr: ImmPointer[Scalar[K.lhs_dtype], ImmUntrackedOrigin],
    b_ptr: ImmPointer[Scalar[K.rhs_dtype], ImmUntrackedOrigin],
    out_tile: DisjointSpan[Scalar[K.out_dtype]],
):
    """Executes binary `kernel` over one cache tile from `a_ptr`, `b_ptr` into `out_tile`.
    """
    var n = len(out_tile)
    if n <= 0:
        return
    var local_k = kernel.copy()
    var out_ptr = out_tile.unsafe_ptr()
    comptime simd_w = simd_binary_width[K]()

    @inline(.always)
    def vec_body[
        width: Int
    ](idx: Int) {imm local_k, imm a_ptr, imm b_ptr, imm out_ptr}:
        var va = a_ptr.unsafe_load[width=width, invariant=True](idx)
        var vb = b_ptr.unsafe_load[width=width, invariant=True](idx)
        out_ptr.unsafe_store(idx, local_k.apply[width](va, vb))

    vectorize[simd_w, unroll_factor=_SIMD_UNROLL](n, vec_body)


# ===-----------------------------------------------------------------------===#
# Heartbeat `ComputeCtx` Divide-and-Conquer over `DisjointSpan`
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _OutOfPlaceSpanTask[K: SimdKernel](Copyable, Deinitable, Movable):
    var kernel_ptr: ImmPointer[Self.K, ImmUntrackedOrigin]
    var in_base: ImmPointer[Scalar[Self.K.dtype], ImmUntrackedOrigin]
    var out_data: DisjointSpan[Scalar[Self.K.out_dtype]]
    var tile_size: Int


def _out_of_place_disjoint_step[
    K: SimdKernel
](mut ctx: ComputeCtx, task: _OutOfPlaceSpanTask[K]) -> Int:
    var n = len(task.out_data)
    if n <= task.tile_size:
        _exec_tile_spans[K](task.kernel_ptr[], task.in_base, task.out_data)
        return 0
    var num_tiles = ceildiv(n, task.tile_size)
    var mid = (num_tiles // 2) * task.tile_size
    var pair = task.out_data.split_at(mid)
    _ = ctx.join_recurse(
        _out_of_place_disjoint_step[K],
        _OutOfPlaceSpanTask[K](
            task.kernel_ptr, task.in_base, pair[0], task.tile_size
        ),
        _OutOfPlaceSpanTask[K](
            task.kernel_ptr,
            task.in_base.unsafe_offset(mid),
            pair[1],
            task.tile_size,
        ),
    )
    return 0


@fieldwise_init
struct _InplaceSpanTask[K: SimdKernel](Copyable, Deinitable, Movable):
    var kernel_ptr: ImmPointer[Self.K, ImmUntrackedOrigin]
    var data: DisjointSpan[Scalar[Self.K.dtype]]
    var tile_size: Int


def _inplace_disjoint_step[
    K: SimdKernel
](mut ctx: ComputeCtx, task: _InplaceSpanTask[K]) -> Int where (
    K.dtype == K.out_dtype
):
    var n = len(task.data)
    if n <= task.tile_size:
        _exec_tile_inplace[K](task.kernel_ptr[], task.data)
        return 0
    var num_tiles = ceildiv(n, task.tile_size)
    var mid = (num_tiles // 2) * task.tile_size
    var pair = task.data.split_at(mid)
    _ = ctx.join_recurse(
        _inplace_disjoint_step[K],
        _InplaceSpanTask[K](task.kernel_ptr, pair[0], task.tile_size),
        _InplaceSpanTask[K](task.kernel_ptr, pair[1], task.tile_size),
    )
    return 0


@fieldwise_init
struct _BinarySpanTask[K: BinarySimdKernel](Copyable, Deinitable, Movable):
    var kernel_ptr: ImmPointer[Self.K, ImmUntrackedOrigin]
    var a_base: ImmPointer[Scalar[Self.K.lhs_dtype], ImmUntrackedOrigin]
    var b_base: ImmPointer[Scalar[Self.K.rhs_dtype], ImmUntrackedOrigin]
    var out_data: DisjointSpan[Scalar[Self.K.out_dtype]]
    var tile_size: Int


def _binary_disjoint_step[
    K: BinarySimdKernel
](mut ctx: ComputeCtx, task: _BinarySpanTask[K]) -> Int:
    var n = len(task.out_data)
    if n <= task.tile_size:
        _exec_binary_tile[K](
            task.kernel_ptr[], task.a_base, task.b_base, task.out_data
        )
        return 0
    var num_tiles = ceildiv(n, task.tile_size)
    var mid = (num_tiles // 2) * task.tile_size
    var pair = task.out_data.split_at(mid)
    _ = ctx.join_recurse(
        _binary_disjoint_step[K],
        _BinarySpanTask[K](
            task.kernel_ptr, task.a_base, task.b_base, pair[0], task.tile_size
        ),
        _BinarySpanTask[K](
            task.kernel_ptr,
            task.a_base.unsafe_offset(mid),
            task.b_base.unsafe_offset(mid),
            pair[1],
            task.tile_size,
        ),
    )
    return 0


# ===-----------------------------------------------------------------------===#
# ParSpanStage & par_span
# ===-----------------------------------------------------------------------===#


struct ParSpanStage[K: SimdKernel](Copyable, Movable):
    """Cache-tiled, 4x-unrolled, register-fused SIMD parallel span stage."""

    comptime in_dtype: DType = Self.K.dtype
    comptime out_dtype: DType = Self.K.out_dtype

    var kernel: Self.K
    var tile_size: Int

    @inline(.always)
    def __init__(
        out self, var kernel: Self.K, tile_size: Int = DEFAULT_SIMD_TILE_SIZE
    ):
        self.kernel = kernel^
        self.tile_size = tile_size if tile_size > 0 else DEFAULT_SIMD_TILE_SIZE

    @inline(.always)
    def _effective_tile_size(self) -> Int:
        return _align_tile_elems[Self.K.out_dtype](self.tile_size)

    @inline(.always)
    def __or__[
        K2: SimdKernel
    ](self, other: ParSpanStage[K2]) -> ParSpanStage[FusedSimd[Self.K, K2]]:
        comptime assert Self.K.out_dtype == K2.dtype, (
            "ParSpanStage `|` dtype mismatch between "
            + reflect[Self.K].name()
            + " and "
            + reflect[K2].name()
            + ": upstream out_dtype must equal downstream dtype"
        )
        var t1 = self._effective_tile_size()
        var t2 = other._effective_tile_size()
        var tile = t1 if t1 < t2 else t2
        return ParSpanStage[FusedSimd[Self.K, K2]](
            FusedSimd[Self.K, K2](self.kernel.copy(), other.kernel.copy()),
            tile_size=tile,
        )

    # ----------------------------------------------------------------------- #
    # Out-of-place zero-copy Span / DisjointSpan APIs
    # ----------------------------------------------------------------------- #

    def apply_disjoint(
        self,
        inp: ImmSpan[Scalar[Self.K.dtype], _],
        outp: DisjointSpan[Scalar[Self.K.out_dtype]],
    ):
        assert len(inp) == len(
            outp
        ), "ParSpanStage: input and output spans must have equal length"
        var n = len(inp)
        if n == 0:
            return
        var eff_tile = self._effective_tile_size()
        var in_base = inp.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
        var off = 0
        while off < n:
            var end = min(off + eff_tile, n)
            _exec_tile_spans[Self.K](
                self.kernel,
                in_base.unsafe_offset(off),
                outp.slice(off, end),
            )
            off = end
        keep(inp)
        keep(outp)
        keep(self)

    @inline(.always)
    def apply_spans(
        self,
        inp: ImmSpan[Scalar[Self.K.dtype], _],
        outp: MutSpan[Scalar[Self.K.out_dtype], _],
    ):
        self.apply_disjoint(inp, DisjointSpan(outp))
        keep(outp)

    def run_disjoint(
        self,
        mut ctx: ComputeCtx,
        inp: ImmSpan[Scalar[Self.K.dtype], _],
        outp: DisjointSpan[Scalar[Self.K.out_dtype]],
    ):
        assert len(inp) == len(
            outp
        ), "ParSpanStage: input and output spans must have equal length"
        var n = len(inp)
        if n == 0:
            return
        var eff_tile = self._effective_tile_size()
        var in_base = inp.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
        if n <= eff_tile:
            _exec_tile_spans[Self.K](self.kernel, in_base, outp)
            keep(inp)
            keep(outp)
            keep(self)
            return
        var k_ptr = Pointer(to=self.kernel).unsafe_origin_cast[
            ImmUntrackedOrigin
        ]()
        _ = _out_of_place_disjoint_step[Self.K](
            ctx,
            _OutOfPlaceSpanTask[Self.K](k_ptr, in_base, outp, eff_tile),
        )
        keep(inp)
        keep(outp)
        keep(self)

    @inline(.always)
    def run_spans(
        self,
        mut ctx: ComputeCtx,
        inp: ImmSpan[Scalar[Self.K.dtype], _],
        outp: MutSpan[Scalar[Self.K.out_dtype], _],
    ):
        self.run_disjoint(ctx, inp, DisjointSpan(outp))
        keep(outp)

    def run_disjoint(
        self,
        mut rt: Runtime[...],
        inp: ImmSpan[Scalar[Self.K.dtype], _],
        outp: DisjointSpan[Scalar[Self.K.out_dtype]],
        shard_idx: Int = 0,
    ):
        assert len(inp) == len(
            outp
        ), "ParSpanStage: input and output spans must have equal length"
        var n = len(inp)
        if n == 0:
            return
        var eff_tile = self._effective_tile_size()
        var in_base = inp.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
        var num_tiles = ceildiv(n, eff_tile)
        if num_tiles <= 1:
            _exec_tile_spans[Self.K](self.kernel, in_base, outp)
            keep(inp)
            keep(outp)
            keep(self)
            return
        var k_ptr = Pointer(to=self.kernel).unsafe_origin_cast[
            ImmUntrackedOrigin
        ]()

        def _run_tiles(
            tile_lo: Int, tile_hi: Int
        ) {imm k_ptr, imm in_base, imm outp, imm n, imm eff_tile}:
            for tile_idx in range(tile_lo, tile_hi):
                var start = tile_idx * eff_tile
                var end = min(start + eff_tile, n)
                _exec_tile_spans[Self.K](
                    k_ptr[],
                    in_base.unsafe_offset(start),
                    outp.slice(start, end),
                )

        var min_chunk = _coarse_min_chunk(num_tiles, rt.num_p_shards())
        rt.parallel_for_chunks(0, num_tiles, min_chunk, _run_tiles, shard_idx)
        keep(inp)
        keep(outp)
        keep(self)

    @inline(.always)
    def run_spans(
        self,
        mut rt: Runtime[...],
        inp: ImmSpan[Scalar[Self.K.dtype], _],
        outp: MutSpan[Scalar[Self.K.out_dtype], _],
        shard_idx: Int = 0,
    ):
        self.run_disjoint(rt, inp, DisjointSpan(outp), shard_idx)
        keep(outp)

    # ----------------------------------------------------------------------- #
    # In-place zero-copy MutSpan / DisjointSpan APIs (K.dtype == K.out_dtype)
    # ----------------------------------------------------------------------- #

    def apply_disjoint_inplace(
        self,
        data: DisjointSpan[Scalar[Self.K.dtype]],
    ) where Self.K.dtype == Self.K.out_dtype:
        var n = len(data)
        if n == 0:
            return
        var eff_tile = self._effective_tile_size()
        var off = 0
        while off < n:
            var end = min(off + eff_tile, n)
            _exec_tile_inplace[Self.K](self.kernel, data.slice(off, end))
            off = end
        keep(data)
        keep(self)

    @inline(.always)
    def apply_inplace(
        self,
        data: MutSpan[Scalar[Self.K.dtype], _],
    ) where Self.K.dtype == Self.K.out_dtype:
        self.apply_disjoint_inplace(DisjointSpan(data))
        keep(data)

    def run_disjoint_inplace(
        self,
        mut ctx: ComputeCtx,
        data: DisjointSpan[Scalar[Self.K.dtype]],
    ) where Self.K.dtype == Self.K.out_dtype:
        var n = len(data)
        if n == 0:
            return
        var eff_tile = self._effective_tile_size()
        if n <= eff_tile:
            _exec_tile_inplace[Self.K](self.kernel, data)
            keep(data)
            keep(self)
            return
        var k_ptr = Pointer(to=self.kernel).unsafe_origin_cast[
            ImmUntrackedOrigin
        ]()
        _ = _inplace_disjoint_step[Self.K](
            ctx, _InplaceSpanTask[Self.K](k_ptr, data, eff_tile)
        )
        keep(data)
        keep(self)

    @inline(.always)
    def run_inplace(
        self,
        mut ctx: ComputeCtx,
        data: MutSpan[Scalar[Self.K.dtype], _],
    ) where Self.K.dtype == Self.K.out_dtype:
        self.run_disjoint_inplace(ctx, DisjointSpan(data))
        keep(data)

    def run_disjoint_inplace(
        self,
        mut rt: Runtime[...],
        data: DisjointSpan[Scalar[Self.K.dtype]],
        shard_idx: Int = 0,
    ) where Self.K.dtype == Self.K.out_dtype:
        var n = len(data)
        if n == 0:
            return
        var eff_tile = self._effective_tile_size()
        var num_tiles = ceildiv(n, eff_tile)
        if num_tiles <= 1:
            _exec_tile_inplace[Self.K](self.kernel, data)
            keep(data)
            keep(self)
            return
        var k_ptr = Pointer(to=self.kernel).unsafe_origin_cast[
            ImmUntrackedOrigin
        ]()

        def _run_tiles(
            tile_lo: Int, tile_hi: Int
        ) {imm k_ptr, imm data, imm n, imm eff_tile}:
            for tile_idx in range(tile_lo, tile_hi):
                var start = tile_idx * eff_tile
                var end = min(start + eff_tile, n)
                _exec_tile_inplace[Self.K](k_ptr[], data.slice(start, end))

        var min_chunk = _coarse_min_chunk(num_tiles, rt.num_p_shards())
        rt.parallel_for_chunks(0, num_tiles, min_chunk, _run_tiles, shard_idx)
        keep(data)
        keep(self)

    @inline(.always)
    def run_inplace(
        self,
        mut rt: Runtime[...],
        data: MutSpan[Scalar[Self.K.dtype], _],
        shard_idx: Int = 0,
    ) where Self.K.dtype == Self.K.out_dtype:
        self.run_disjoint_inplace(rt, DisjointSpan(data), shard_idx)
        keep(data)

    # ----------------------------------------------------------------------- #
    # Convenient List overloads (out-of-place & in-place)
    # ----------------------------------------------------------------------- #

    def apply(
        self, inp: List[Scalar[Self.K.dtype]]
    ) -> List[Scalar[Self.K.out_dtype]]:
        var n = len(inp)
        if n == 0:
            return List[Scalar[Self.K.out_dtype]]()
        var out = List[Scalar[Self.K.out_dtype]](unsafe_uninit_length=n)
        self.apply_spans(Span(inp), MutSpan(out))
        keep(inp)
        return out^

    @inline(.always)
    def __call__(
        self, inp: List[Scalar[Self.K.dtype]]
    ) -> List[Scalar[Self.K.out_dtype]]:
        return self.apply(inp)

    def run(
        self, mut ctx: ComputeCtx, inp: List[Scalar[Self.K.dtype]]
    ) -> List[Scalar[Self.K.out_dtype]]:
        var n = len(inp)
        if n == 0:
            return List[Scalar[Self.K.out_dtype]]()
        var out = List[Scalar[Self.K.out_dtype]](unsafe_uninit_length=n)
        self.run_spans(ctx, Span(inp), MutSpan(out))
        keep(inp)
        return out^

    def run(
        self,
        mut rt: Runtime[...],
        inp: List[Scalar[Self.K.dtype]],
        shard_idx: Int = 0,
    ) -> List[Scalar[Self.K.out_dtype]]:
        var n = len(inp)
        if n == 0:
            return List[Scalar[Self.K.out_dtype]]()
        var out = List[Scalar[Self.K.out_dtype]](unsafe_uninit_length=n)
        self.run_spans(rt, Span(inp), MutSpan(out), shard_idx)
        keep(inp)
        return out^

    @inline(.always)
    def apply_inplace(
        self, mut data: List[Scalar[Self.K.dtype]]
    ) where Self.K.dtype == Self.K.out_dtype:
        self.apply_inplace(MutSpan(data))

    @inline(.always)
    def run_inplace(
        self, mut ctx: ComputeCtx, mut data: List[Scalar[Self.K.dtype]]
    ) where Self.K.dtype == Self.K.out_dtype:
        self.run_inplace(ctx, MutSpan(data))

    @inline(.always)
    def run_inplace(
        self,
        mut rt: Runtime[...],
        mut data: List[Scalar[Self.K.dtype]],
        shard_idx: Int = 0,
    ) where Self.K.dtype == Self.K.out_dtype:
        self.run_inplace(rt, MutSpan(data), shard_idx)


@inline(.always)
def par_span[
    K: SimdKernel
](kernel: K, tile_size: Int = DEFAULT_SIMD_TILE_SIZE) -> ParSpanStage[K]:
    """Create a cache-tiled `ParSpanStage` wrapping `kernel`."""
    return ParSpanStage[K](kernel.copy(), tile_size=tile_size)


# ===-----------------------------------------------------------------------===#
# Multi-Input `ZipSpanStage` / `zip_with` & `axpy` (4.3)
# ===-----------------------------------------------------------------------===#


struct ZipSpanStage[K: BinarySimdKernel](Copyable, Movable):
    """Cache-tiled, 4x-unrolled binary SIMD stage combining two input spans."""

    var kernel: Self.K
    var tile_size: Int

    @inline(.always)
    def __init__(
        out self, var kernel: Self.K, tile_size: Int = DEFAULT_SIMD_TILE_SIZE
    ):
        self.kernel = kernel^
        self.tile_size = tile_size if tile_size > 0 else DEFAULT_SIMD_TILE_SIZE

    @inline(.always)
    def _effective_tile_size(self) -> Int:
        return _align_tile_elems[Self.K.out_dtype](self.tile_size)

    def apply_disjoint(
        self,
        a: ImmSpan[Scalar[Self.K.lhs_dtype], _],
        b: ImmSpan[Scalar[Self.K.rhs_dtype], _],
        outp: DisjointSpan[Scalar[Self.K.out_dtype]],
    ):
        assert len(a) == len(b) and len(a) == len(
            outp
        ), "ZipSpanStage: input and output spans must have equal length"
        var n = len(a)
        if n == 0:
            return
        var eff_tile = self._effective_tile_size()
        var a_base = a.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
        var b_base = b.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
        var off = 0
        while off < n:
            var end = min(off + eff_tile, n)
            _exec_binary_tile[Self.K](
                self.kernel,
                a_base.unsafe_offset(off),
                b_base.unsafe_offset(off),
                outp.slice(off, end),
            )
            off = end
        keep(a)
        keep(b)
        keep(outp)
        keep(self)

    @inline(.always)
    def apply_spans(
        self,
        a: ImmSpan[Scalar[Self.K.lhs_dtype], _],
        b: ImmSpan[Scalar[Self.K.rhs_dtype], _],
        outp: MutSpan[Scalar[Self.K.out_dtype], _],
    ):
        self.apply_disjoint(a, b, DisjointSpan(outp))
        keep(outp)

    def run_disjoint(
        self,
        mut ctx: ComputeCtx,
        a: ImmSpan[Scalar[Self.K.lhs_dtype], _],
        b: ImmSpan[Scalar[Self.K.rhs_dtype], _],
        outp: DisjointSpan[Scalar[Self.K.out_dtype]],
    ):
        assert len(a) == len(b) and len(a) == len(
            outp
        ), "ZipSpanStage: input and output spans must have equal length"
        var n = len(a)
        if n == 0:
            return
        var eff_tile = self._effective_tile_size()
        var a_base = a.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
        var b_base = b.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
        if n <= eff_tile:
            _exec_binary_tile[Self.K](self.kernel, a_base, b_base, outp)
            keep(a)
            keep(b)
            keep(outp)
            keep(self)
            return
        var k_ptr = Pointer(to=self.kernel).unsafe_origin_cast[
            ImmUntrackedOrigin
        ]()
        _ = _binary_disjoint_step[Self.K](
            ctx, _BinarySpanTask[Self.K](k_ptr, a_base, b_base, outp, eff_tile)
        )
        keep(a)
        keep(b)
        keep(outp)
        keep(self)

    @inline(.always)
    def run_spans(
        self,
        mut ctx: ComputeCtx,
        a: ImmSpan[Scalar[Self.K.lhs_dtype], _],
        b: ImmSpan[Scalar[Self.K.rhs_dtype], _],
        outp: MutSpan[Scalar[Self.K.out_dtype], _],
    ):
        self.run_disjoint(ctx, a, b, DisjointSpan(outp))
        keep(outp)

    def run_disjoint(
        self,
        mut rt: Runtime[...],
        a: ImmSpan[Scalar[Self.K.lhs_dtype], _],
        b: ImmSpan[Scalar[Self.K.rhs_dtype], _],
        outp: DisjointSpan[Scalar[Self.K.out_dtype]],
        shard_idx: Int = 0,
    ):
        assert len(a) == len(b) and len(a) == len(
            outp
        ), "ZipSpanStage: input and output spans must have equal length"
        var n = len(a)
        if n == 0:
            return
        var eff_tile = self._effective_tile_size()
        var a_base = a.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
        var b_base = b.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
        var num_tiles = ceildiv(n, eff_tile)
        if num_tiles <= 1:
            _exec_binary_tile[Self.K](self.kernel, a_base, b_base, outp)
            keep(a)
            keep(b)
            keep(outp)
            keep(self)
            return
        var k_ptr = Pointer(to=self.kernel).unsafe_origin_cast[
            ImmUntrackedOrigin
        ]()

        def _run_tiles(
            tile_lo: Int, tile_hi: Int
        ) {imm k_ptr, imm a_base, imm b_base, imm outp, imm n, imm eff_tile}:
            for tile_idx in range(tile_lo, tile_hi):
                var start = tile_idx * eff_tile
                var end = min(start + eff_tile, n)
                _exec_binary_tile[Self.K](
                    k_ptr[],
                    a_base.unsafe_offset(start),
                    b_base.unsafe_offset(start),
                    outp.slice(start, end),
                )

        var min_chunk = _coarse_min_chunk(num_tiles, rt.num_p_shards())
        rt.parallel_for_chunks(0, num_tiles, min_chunk, _run_tiles, shard_idx)
        keep(a)
        keep(b)
        keep(outp)
        keep(self)

    @inline(.always)
    def run_spans(
        self,
        mut rt: Runtime[...],
        a: ImmSpan[Scalar[Self.K.lhs_dtype], _],
        b: ImmSpan[Scalar[Self.K.rhs_dtype], _],
        outp: MutSpan[Scalar[Self.K.out_dtype], _],
        shard_idx: Int = 0,
    ):
        self.run_disjoint(rt, a, b, DisjointSpan(outp), shard_idx)
        keep(outp)


@inline(.always)
def zip_with[
    K: BinarySimdKernel
](kernel: K, tile_size: Int = DEFAULT_SIMD_TILE_SIZE) -> ZipSpanStage[K]:
    """Creates a cache-tiled binary SIMD stage combining two input spans."""
    return ZipSpanStage[K](kernel.copy(), tile_size=tile_size)


@inline(.always)
def axpy[
    dt: DType
](
    alpha: Scalar[dt],
    x: ImmSpan[Scalar[dt], _],
    y: ImmSpan[Scalar[dt], _],
    outp: MutSpan[Scalar[dt], _],
):
    """Computes `out[i] = alpha * x[i] + y[i]` with 4x-unrolled FMA (0 allocs).
    """
    zip_with(AxpySimd[dt](alpha)).apply_spans(x, y, outp)


@inline(.always)
def axpy[
    dt: DType
](
    mut rt: Runtime[...],
    alpha: Scalar[dt],
    x: ImmSpan[Scalar[dt], _],
    y: ImmSpan[Scalar[dt], _],
    outp: MutSpan[Scalar[dt], _],
    shard_idx: Int = 0,
):
    """Parallel `out[i] = alpha * x[i] + y[i]` on `Runtime` (0 allocs)."""
    zip_with(AxpySimd[dt](alpha)).run_spans(rt, x, y, outp, shard_idx)


# ===-----------------------------------------------------------------------===#
# Register-Fused SIMD Reductions (`simd_sum`, `simd_min`, `simd_max`, `simd_dot`)
# & Prefix Scan (`simd_prefix_sum`, `simd_prefix_sum_inplace`, 4.3)
# ===-----------------------------------------------------------------------===#


def _sum_range[
    dt: DType
](ptr: ImmPointer[Scalar[dt], ImmUntrackedOrigin], lo: Int, hi: Int) -> Scalar[
    dt
]:
    var n = hi - lo
    if n <= 0:
        return Scalar[dt](0)
    comptime w = simd_width_of[dt]()
    var acc0 = SIMD[dt, w](0)
    var acc1 = SIMD[dt, w](0)
    var acc2 = SIMD[dt, w](0)
    var acc3 = SIMD[dt, w](0)
    var i = lo
    var step4 = w * 4
    while i + step4 <= hi:
        acc0 += ptr.unsafe_load[width=w, invariant=True](i)
        acc1 += ptr.unsafe_load[width=w, invariant=True](i + w)
        acc2 += ptr.unsafe_load[width=w, invariant=True](i + w * 2)
        acc3 += ptr.unsafe_load[width=w, invariant=True](i + w * 3)
        i += step4
    acc0 = (acc0 + acc1) + (acc2 + acc3)
    while i + w <= hi:
        acc0 += ptr.unsafe_load[width=w, invariant=True](i)
        i += w
    var total = acc0.reduce_add()
    while i < hi:
        total += ptr[unsafe_offset=i]
        i += 1
    return total


def simd_sum[dt: DType](data: ImmSpan[Scalar[dt], _]) -> Scalar[dt]:
    """4x-unrolled register-fused SIMD sum reduction (0 allocs)."""
    var ptr = data.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
    var res = _sum_range[dt](ptr, 0, len(data))
    keep(data)
    return res


@fieldwise_init
struct _SumRangeTask[dt: DType](Copyable, Deinitable, Movable):
    var lo: Int
    var hi: Int
    var p: ImmPointer[Scalar[Self.dt], ImmUntrackedOrigin]
    var tile: Int


def _sum_range_step[
    dt: DType
](mut c: ComputeCtx, r: _SumRangeTask[dt]) -> Scalar[dt]:
    if r.hi - r.lo <= r.tile:
        return _sum_range[dt](r.p, r.lo, r.hi)
    var mid = r.lo + ((r.hi - r.lo) // 2)
    var pair = c.join_recurse(
        _sum_range_step[dt],
        _SumRangeTask[dt](r.lo, mid, r.p, r.tile),
        _SumRangeTask[dt](mid, r.hi, r.p, r.tile),
    )
    return pair[0] + pair[1]


def simd_sum[
    dt: DType
](
    mut ctx: ComputeCtx,
    data: ImmSpan[Scalar[dt], _],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
) -> Scalar[dt]:
    """Parallel register-fused SIMD sum reduction over `ComputeCtx` (0 allocs).
    """
    var n = len(data)
    if n == 0:
        return Scalar[dt](0)
    var ptr = data.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
    var eff_tile = _align_tile_elems[dt](tile_size)
    if n <= eff_tile:
        var res = _sum_range[dt](ptr, 0, n)
        keep(data)
        return res
    var out = _sum_range_step[dt](ctx, _SumRangeTask[dt](0, n, ptr, eff_tile))
    keep(data)
    return out


def _min_range[
    dt: DType
](ptr: ImmPointer[Scalar[dt], ImmUntrackedOrigin], lo: Int, hi: Int) -> Scalar[
    dt
]:
    comptime w = simd_width_of[dt]()
    var first = ptr[unsafe_offset=lo]
    var acc0 = SIMD[dt, w](first)
    var acc1 = SIMD[dt, w](first)
    var i = lo
    var step2 = w * 2
    while i + step2 <= hi:
        acc0 = min(acc0, ptr.unsafe_load[width=w, invariant=True](i))
        acc1 = min(acc1, ptr.unsafe_load[width=w, invariant=True](i + w))
        i += step2
    acc0 = min(acc0, acc1)
    while i + w <= hi:
        acc0 = min(acc0, ptr.unsafe_load[width=w, invariant=True](i))
        i += w
    var best = acc0.reduce_min()
    while i < hi:
        var v = ptr[unsafe_offset=i]
        if v < best:
            best = v
        i += 1
    return best


def simd_min[dt: DType](data: ImmSpan[Scalar[dt], _]) -> Scalar[dt]:
    """Register-fused SIMD minimum reduction (0 allocs; requires `len(data) > 0`).
    """
    assert len(data) > 0, "simd_min requires non-empty span"
    var ptr = data.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
    var res = _min_range[dt](ptr, 0, len(data))
    keep(data)
    return res


def _max_range[
    dt: DType
](ptr: ImmPointer[Scalar[dt], ImmUntrackedOrigin], lo: Int, hi: Int) -> Scalar[
    dt
]:
    comptime w = simd_width_of[dt]()
    var first = ptr[unsafe_offset=lo]
    var acc0 = SIMD[dt, w](first)
    var acc1 = SIMD[dt, w](first)
    var i = lo
    var step2 = w * 2
    while i + step2 <= hi:
        acc0 = max(acc0, ptr.unsafe_load[width=w, invariant=True](i))
        acc1 = max(acc1, ptr.unsafe_load[width=w, invariant=True](i + w))
        i += step2
    acc0 = max(acc0, acc1)
    while i + w <= hi:
        acc0 = max(acc0, ptr.unsafe_load[width=w, invariant=True](i))
        i += w
    var best = acc0.reduce_max()
    while i < hi:
        var v = ptr[unsafe_offset=i]
        if v > best:
            best = v
        i += 1
    return best


def simd_max[dt: DType](data: ImmSpan[Scalar[dt], _]) -> Scalar[dt]:
    """Register-fused SIMD maximum reduction (0 allocs; requires `len(data) > 0`).
    """
    assert len(data) > 0, "simd_max requires non-empty span"
    var ptr = data.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
    var res = _max_range[dt](ptr, 0, len(data))
    keep(data)
    return res


def _dot_range[
    dt: DType
](
    a: ImmPointer[Scalar[dt], ImmUntrackedOrigin],
    b: ImmPointer[Scalar[dt], ImmUntrackedOrigin],
    lo: Int,
    hi: Int,
) -> Scalar[dt]:
    var n = hi - lo
    if n <= 0:
        return Scalar[dt](0)
    comptime w = simd_width_of[dt]()
    var acc0 = SIMD[dt, w](0)
    var acc1 = SIMD[dt, w](0)
    var acc2 = SIMD[dt, w](0)
    var acc3 = SIMD[dt, w](0)
    var i = lo
    var step4 = w * 4
    while i + step4 <= hi:
        var a0 = a.unsafe_load[width=w, invariant=True](i)
        var b0 = b.unsafe_load[width=w, invariant=True](i)
        var a1 = a.unsafe_load[width=w, invariant=True](i + w)
        var b1 = b.unsafe_load[width=w, invariant=True](i + w)
        var a2 = a.unsafe_load[width=w, invariant=True](i + w * 2)
        var b2 = b.unsafe_load[width=w, invariant=True](i + w * 2)
        var a3 = a.unsafe_load[width=w, invariant=True](i + w * 3)
        var b3 = b.unsafe_load[width=w, invariant=True](i + w * 3)
        comptime if dt.is_floating_point():
            acc0 = a0.fma(b0, acc0)
            acc1 = a1.fma(b1, acc1)
            acc2 = a2.fma(b2, acc2)
            acc3 = a3.fma(b3, acc3)
        else:
            acc0 += a0 * b0
            acc1 += a1 * b1
            acc2 += a2 * b2
            acc3 += a3 * b3
        i += step4
    acc0 = (acc0 + acc1) + (acc2 + acc3)
    while i + w <= hi:
        var av = a.unsafe_load[width=w, invariant=True](i)
        var bv = b.unsafe_load[width=w, invariant=True](i)
        comptime if dt.is_floating_point():
            acc0 = av.fma(bv, acc0)
        else:
            acc0 += av * bv
        i += w
    var total = acc0.reduce_add()
    while i < hi:
        total += a[unsafe_offset=i] * b[unsafe_offset=i]
        i += 1
    return total


def simd_dot[
    dt: DType
](a: ImmSpan[Scalar[dt], _], b: ImmSpan[Scalar[dt], _]) -> Scalar[dt]:
    """4x-unrolled FMA register-fused dot product `sum(a[i] * b[i])` (0 allocs).
    """
    assert len(a) == len(b), "simd_dot requires equal-length spans"
    var ap = a.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
    var bp = b.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
    var res = _dot_range[dt](ap, bp, 0, len(a))
    keep(a)
    keep(b)
    return res


@fieldwise_init
struct _DotRangeTask[dt: DType](Copyable, Deinitable, Movable):
    var lo: Int
    var hi: Int
    var ap: ImmPointer[Scalar[Self.dt], ImmUntrackedOrigin]
    var bp: ImmPointer[Scalar[Self.dt], ImmUntrackedOrigin]
    var tile: Int


def _dot_range_step[
    dt: DType
](mut c: ComputeCtx, r: _DotRangeTask[dt]) -> Scalar[dt]:
    if r.hi - r.lo <= r.tile:
        return _dot_range[dt](r.ap, r.bp, r.lo, r.hi)
    var mid = r.lo + ((r.hi - r.lo) // 2)
    var pair = c.join_recurse(
        _dot_range_step[dt],
        _DotRangeTask[dt](r.lo, mid, r.ap, r.bp, r.tile),
        _DotRangeTask[dt](mid, r.hi, r.ap, r.bp, r.tile),
    )
    return pair[0] + pair[1]


def simd_dot[
    dt: DType
](
    mut ctx: ComputeCtx,
    a: ImmSpan[Scalar[dt], _],
    b: ImmSpan[Scalar[dt], _],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
) -> Scalar[dt]:
    """Parallel 4x-unrolled FMA dot product over `ComputeCtx` (0 allocs)."""
    assert len(a) == len(b), "simd_dot requires equal-length spans"
    var n = len(a)
    if n == 0:
        return Scalar[dt](0)
    var ap = a.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
    var bp = b.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
    var eff_tile = _align_tile_elems[dt](tile_size)
    if n <= eff_tile:
        var res = _dot_range[dt](ap, bp, 0, n)
        keep(a)
        keep(b)
        return res
    var out = _dot_range_step[dt](
        ctx, _DotRangeTask[dt](0, n, ap, bp, eff_tile)
    )
    keep(a)
    keep(b)
    return out


comptime _PREFIX_MAX_BLOCKS: Int = 256


@inline(.always)
def _compute_block_size[
    dt: DType
](n: Int, tile_size: Int, max_blocks: Int) -> Int:
    """Computes cache-line-aligned block size capping block count at `max_blocks`.
    """
    var eff_tile = _align_tile_elems[dt](tile_size)
    var cap = max_blocks if max_blocks > 0 else _PREFIX_MAX_BLOCKS
    if ceildiv(n, eff_tile) > cap:
        return _align_tile_elems[dt](ceildiv(n, cap))
    return eff_tile


def _prefix_sum_range[
    dt: DType
](
    ip: ImmPointer[Scalar[dt], ImmUntrackedOrigin],
    op: MutPointer[Scalar[dt], MutUntrackedOrigin],
    lo: Int,
    hi: Int,
) -> Scalar[dt]:
    if hi <= lo:
        return Scalar[dt](0)
    comptime w = simd_width_of[dt]()
    var carry = Scalar[dt](0)
    var i = lo
    while i + w <= hi:
        var v = ip.unsafe_load[width=w, invariant=True](i)
        # In-register Hillis-Steele log2(w) prefix scan!
        var cur = v
        comptime for step in range(8):
            comptime off = 1 << step
            comptime if off < w:
                cur = cur + cur.shift_right[off]()
        cur = cur + SIMD[dt, w](carry)
        op.unsafe_store(i, cur)
        carry = cur[w - 1]
        i += w
    while i < hi:
        carry += ip[unsafe_offset=i]
        op[unsafe_offset=i] = carry
        i += 1
    return carry


def _prefix_sum_inplace_range[
    dt: DType
](p: MutPointer[Scalar[dt], MutUntrackedOrigin], lo: Int, hi: Int) -> Scalar[
    dt
]:
    if hi <= lo:
        return Scalar[dt](0)
    comptime w = simd_width_of[dt]()
    var carry = Scalar[dt](0)
    var i = lo
    while i + w <= hi:
        var v = p.unsafe_load[width=w](i)
        var cur = v
        comptime for step in range(8):
            comptime off = 1 << step
            comptime if off < w:
                cur = cur + cur.shift_right[off]()
        cur = cur + SIMD[dt, w](carry)
        p.unsafe_store(i, cur)
        carry = cur[w - 1]
        i += w
    while i < hi:
        carry += p[unsafe_offset=i]
        p[unsafe_offset=i] = carry
        i += 1
    return carry


def _add_offset_range[
    dt: DType
](
    p: MutPointer[Scalar[dt], MutUntrackedOrigin],
    lo: Int,
    hi: Int,
    offset: Scalar[dt],
):
    if hi <= lo:
        return
    comptime w = simd_width_of[dt]()
    var off_v = SIMD[dt, w](offset)
    var i = lo
    var step4 = w * 4
    while i + step4 <= hi:
        p.unsafe_store(i, p.unsafe_load[width=w](i) + off_v)
        p.unsafe_store(i + w, p.unsafe_load[width=w](i + w) + off_v)
        p.unsafe_store(i + w * 2, p.unsafe_load[width=w](i + w * 2) + off_v)
        p.unsafe_store(i + w * 3, p.unsafe_load[width=w](i + w * 3) + off_v)
        i += step4
    while i + w <= hi:
        p.unsafe_store(i, p.unsafe_load[width=w](i) + off_v)
        i += w
    while i < hi:
        p[unsafe_offset=i] += offset
        i += 1


@fieldwise_init
struct _PrefixPass1Task[dt: DType](Copyable, Deinitable, Movable):
    var b_lo: Int
    var b_hi: Int
    var n: Int
    var block_size: Int
    var ip: ImmPointer[Scalar[Self.dt], ImmUntrackedOrigin]
    var op: MutPointer[Scalar[Self.dt], MutUntrackedOrigin]
    var block_sums: MutPointer[Scalar[Self.dt], MutUntrackedOrigin]


def _prefix_pass1_step[
    dt: DType, inplace: Bool
](mut ctx: ComputeCtx, task: _PrefixPass1Task[dt]) -> Int:
    if task.b_hi - task.b_lo <= 1:
        var b = task.b_lo
        var lo = b * task.block_size
        var hi = min(lo + task.block_size, task.n)
        comptime if inplace:
            task.block_sums[unsafe_offset=b] = _prefix_sum_inplace_range[dt](
                task.op, lo, hi
            )
        else:
            task.block_sums[unsafe_offset=b] = _prefix_sum_range[dt](
                task.ip, task.op, lo, hi
            )
        return 0
    var b_mid = task.b_lo + (task.b_hi - task.b_lo) // 2
    _ = ctx.join_recurse(
        _prefix_pass1_step[dt, inplace],
        _PrefixPass1Task[dt](
            task.b_lo,
            b_mid,
            task.n,
            task.block_size,
            task.ip,
            task.op,
            task.block_sums,
        ),
        _PrefixPass1Task[dt](
            b_mid,
            task.b_hi,
            task.n,
            task.block_size,
            task.ip,
            task.op,
            task.block_sums,
        ),
    )
    return 0


@fieldwise_init
struct _PrefixPass2Task[dt: DType](Copyable, Deinitable, Movable):
    var b_lo: Int
    var b_hi: Int
    var n: Int
    var block_size: Int
    var op: MutPointer[Scalar[Self.dt], MutUntrackedOrigin]
    var offsets: ImmPointer[Scalar[Self.dt], ImmUntrackedOrigin]


def _prefix_pass2_step[
    dt: DType
](mut ctx: ComputeCtx, task: _PrefixPass2Task[dt]) -> Int:
    if task.b_hi - task.b_lo <= 1:
        var b = task.b_lo
        var lo = b * task.block_size
        var hi = min(lo + task.block_size, task.n)
        _add_offset_range[dt](task.op, lo, hi, task.offsets[unsafe_offset=b])
        return 0
    var b_mid = task.b_lo + (task.b_hi - task.b_lo) // 2
    _ = ctx.join_recurse(
        _prefix_pass2_step[dt],
        _PrefixPass2Task[dt](
            task.b_lo, b_mid, task.n, task.block_size, task.op, task.offsets
        ),
        _PrefixPass2Task[dt](
            b_mid, task.b_hi, task.n, task.block_size, task.op, task.offsets
        ),
    )
    return 0


def _parallel_prefix_impl[
    dt: DType, inplace: Bool
](
    mut ctx: ComputeCtx,
    n: Int,
    ip: ImmPointer[Scalar[dt], ImmUntrackedOrigin],
    op: MutPointer[Scalar[dt], MutUntrackedOrigin],
    block_sums_ptr: MutPointer[Scalar[dt], MutUntrackedOrigin],
    block_size: Int,
    num_blocks: Int,
):
    _ = _prefix_pass1_step[dt, inplace](
        ctx,
        _PrefixPass1Task[dt](
            0, num_blocks, n, block_size, ip, op, block_sums_ptr
        ),
    )
    var running = Scalar[dt](0)
    for b in range(num_blocks):
        var blk_sum = block_sums_ptr[unsafe_offset=b]
        block_sums_ptr[unsafe_offset=b] = running
        running += blk_sum
    if num_blocks > 1:
        var imm_offsets = block_sums_ptr.unsafe_mut_cast[
            False
        ]().unsafe_origin_cast[ImmUntrackedOrigin]()
        _ = _prefix_pass2_step[dt](
            ctx,
            _PrefixPass2Task[dt](1, num_blocks, n, block_size, op, imm_offsets),
        )


def simd_prefix_sum[
    dt: DType
](inp: ImmSpan[Scalar[dt], _], outp: MutSpan[Scalar[dt], _]):
    """Zero-allocation inclusive prefix sum (`outp[i] = sum(inp[0..=i])`)."""
    assert len(inp) == len(
        outp
    ), "simd_prefix_sum: input and output spans must have equal length"
    var n = len(inp)
    if n == 0:
        return
    var ip = inp.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
    var op = outp.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    _ = _prefix_sum_range[dt](ip, op, 0, n)
    keep(inp)
    keep(outp)


@inline(.always)
def simd_prefix_sum[
    dt: DType
](inp: ImmSpan[Scalar[dt], _], outp: DisjointSpan[Scalar[dt]]):
    """Zero-allocation inclusive prefix sum into `DisjointSpan`."""
    assert len(inp) == len(
        outp
    ), "simd_prefix_sum: input and output spans must have equal length"
    var n = len(inp)
    if n == 0:
        return
    var ip = inp.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
    var op = outp.unsafe_ptr()
    _ = _prefix_sum_range[dt](ip, op, 0, n)
    keep(inp)
    keep(outp)


def simd_prefix_sum[
    dt: DType
](
    mut ctx: ComputeCtx,
    inp: ImmSpan[Scalar[dt], _],
    outp: DisjointSpan[Scalar[dt]],
    scratch: DisjointSpan[Scalar[dt]],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
):
    """Two-pass parallel inclusive prefix sum over `ComputeCtx` using `scratch` (0 heap allocs).
    """
    assert len(inp) == len(
        outp
    ), "simd_prefix_sum: input and output spans must have equal length"
    var n = len(inp)
    if n == 0:
        return
    var ip = inp.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
    var op = outp.unsafe_ptr()
    var eff_tile = _align_tile_elems[dt](tile_size)
    if n <= eff_tile:
        _ = _prefix_sum_range[dt](ip, op, 0, n)
        keep(inp)
        keep(outp)
        return
    if len(scratch) > 0:
        var block_size = _compute_block_size[dt](n, tile_size, len(scratch))
        var num_blocks = ceildiv(n, block_size)
        if num_blocks <= 1:
            _ = _prefix_sum_range[dt](ip, op, 0, n)
            keep(inp)
            keep(outp)
            return
        _parallel_prefix_impl[dt, False](
            ctx, n, ip, op, scratch.unsafe_ptr(), block_size, num_blocks
        )
        keep(scratch)
        keep(inp)
        keep(outp)
        return
    var stack_sums = Array[Scalar[dt], _PREFIX_MAX_BLOCKS](fill=Scalar[dt](0))
    var block_size = _compute_block_size[dt](n, tile_size, _PREFIX_MAX_BLOCKS)
    var num_blocks = ceildiv(n, block_size)
    if num_blocks <= 1:
        _ = _prefix_sum_range[dt](ip, op, 0, n)
        keep(inp)
        keep(outp)
        return
    var bptr = Pointer(to=stack_sums[0]).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    _parallel_prefix_impl[dt, False](
        ctx, n, ip, op, bptr, block_size, num_blocks
    )
    keep(stack_sums)
    keep(inp)
    keep(outp)


@inline(.always)
def simd_prefix_sum[
    dt: DType
](
    mut ctx: ComputeCtx,
    inp: ImmSpan[Scalar[dt], _],
    outp: MutSpan[Scalar[dt], _],
    scratch: MutSpan[Scalar[dt], _],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
):
    """Two-pass parallel inclusive prefix sum over `ComputeCtx` using `scratch` (0 heap allocs).
    """
    simd_prefix_sum(
        ctx, inp, DisjointSpan(outp), DisjointSpan(scratch), tile_size
    )
    keep(outp)
    keep(scratch)


def simd_prefix_sum[
    dt: DType
](
    mut ctx: ComputeCtx,
    inp: ImmSpan[Scalar[dt], _],
    outp: DisjointSpan[Scalar[dt]],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
):
    """Two-pass parallel inclusive prefix sum over `ComputeCtx` & `DisjointSpan` (0 heap allocs).
    """
    assert len(inp) == len(
        outp
    ), "simd_prefix_sum: input and output spans must have equal length"
    var n = len(inp)
    if n == 0:
        return
    var ip = inp.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
    var op = outp.unsafe_ptr()
    var block_size = _compute_block_size[dt](n, tile_size, _PREFIX_MAX_BLOCKS)
    var num_blocks = ceildiv(n, block_size)
    if num_blocks <= 1:
        _ = _prefix_sum_range[dt](ip, op, 0, n)
        keep(inp)
        keep(outp)
        return
    var stack_sums = Array[Scalar[dt], _PREFIX_MAX_BLOCKS](fill=Scalar[dt](0))
    var bptr = Pointer(to=stack_sums[0]).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    _parallel_prefix_impl[dt, False](
        ctx, n, ip, op, bptr, block_size, num_blocks
    )
    keep(stack_sums)
    keep(inp)
    keep(outp)


@inline(.always)
def simd_prefix_sum[
    dt: DType
](
    mut ctx: ComputeCtx,
    inp: ImmSpan[Scalar[dt], _],
    outp: MutSpan[Scalar[dt], _],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
):
    """Two-pass parallel inclusive prefix sum over `ComputeCtx` (0 heap allocs).
    """
    simd_prefix_sum(ctx, inp, DisjointSpan(outp), tile_size)
    keep(outp)


def simd_prefix_sum[
    dt: DType
](
    mut rt: Runtime[...],
    inp: ImmSpan[Scalar[dt], _],
    outp: DisjointSpan[Scalar[dt]],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
    shard_idx: Int = 0,
):
    """Two-pass parallel inclusive prefix sum on `Runtime` over `DisjointSpan` (0 heap allocs).
    """
    assert len(inp) == len(
        outp
    ), "simd_prefix_sum: input and output spans must have equal length"
    var n = len(inp)
    if n == 0:
        return
    var eff_tile = _align_tile_elems[dt](tile_size)
    if n <= eff_tile:
        simd_prefix_sum(inp, outp)
        return
    var in_span = Span[Scalar[dt], ImmUntrackedOrigin](
        unsafe_ptr=inp.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin](),
        length=n,
    )

    def _run(mut ctx: ComputeCtx) {imm in_span, imm outp, imm eff_tile}:
        simd_prefix_sum(ctx, in_span, outp, eff_tile)

    rt.compute(_run, shard_idx)
    keep(inp)
    keep(outp)


@inline(.always)
def simd_prefix_sum[
    dt: DType
](
    mut rt: Runtime[...],
    inp: ImmSpan[Scalar[dt], _],
    outp: MutSpan[Scalar[dt], _],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
    shard_idx: Int = 0,
):
    """Two-pass parallel inclusive prefix sum on `Runtime` (0 heap allocs)."""
    simd_prefix_sum(rt, inp, DisjointSpan(outp), tile_size, shard_idx)
    keep(outp)


def simd_prefix_sum_inplace[dt: DType](data: MutSpan[Scalar[dt], _]):
    """Zero-allocation in-place inclusive prefix sum."""
    var n = len(data)
    if n == 0:
        return
    var p = data.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    _ = _prefix_sum_inplace_range[dt](p, 0, n)
    keep(data)


@inline(.always)
def simd_prefix_sum_inplace[dt: DType](data: DisjointSpan[Scalar[dt]]):
    """Zero-allocation in-place inclusive prefix sum over `DisjointSpan`."""
    var n = len(data)
    if n == 0:
        return
    _ = _prefix_sum_inplace_range[dt](data.unsafe_ptr(), 0, n)
    keep(data)


def simd_prefix_sum_inplace[
    dt: DType
](
    mut ctx: ComputeCtx,
    data: DisjointSpan[Scalar[dt]],
    scratch: DisjointSpan[Scalar[dt]],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
):
    """Two-pass parallel in-place inclusive prefix sum over `ComputeCtx` using `scratch` (0 heap allocs).
    """
    var n = len(data)
    if n == 0:
        return
    var op = data.unsafe_ptr()
    var ip = op.unsafe_mut_cast[False]().unsafe_origin_cast[
        ImmUntrackedOrigin
    ]()
    var eff_tile = _align_tile_elems[dt](tile_size)
    if n <= eff_tile:
        _ = _prefix_sum_inplace_range[dt](op, 0, n)
        keep(data)
        return
    if len(scratch) > 0:
        var block_size = _compute_block_size[dt](n, tile_size, len(scratch))
        var num_blocks = ceildiv(n, block_size)
        if num_blocks <= 1:
            _ = _prefix_sum_inplace_range[dt](op, 0, n)
            keep(data)
            return
        _parallel_prefix_impl[dt, True](
            ctx, n, ip, op, scratch.unsafe_ptr(), block_size, num_blocks
        )
        keep(scratch)
        keep(data)
        return
    var stack_sums = Array[Scalar[dt], _PREFIX_MAX_BLOCKS](fill=Scalar[dt](0))
    var block_size = _compute_block_size[dt](n, tile_size, _PREFIX_MAX_BLOCKS)
    var num_blocks = ceildiv(n, block_size)
    if num_blocks <= 1:
        _ = _prefix_sum_inplace_range[dt](op, 0, n)
        keep(data)
        return
    var bptr = Pointer(to=stack_sums[0]).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    _parallel_prefix_impl[dt, True](
        ctx, n, ip, op, bptr, block_size, num_blocks
    )
    keep(stack_sums)
    keep(data)


@inline(.always)
def simd_prefix_sum_inplace[
    dt: DType
](
    mut ctx: ComputeCtx,
    data: MutSpan[Scalar[dt], _],
    scratch: MutSpan[Scalar[dt], _],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
):
    """Two-pass parallel in-place inclusive prefix sum over `ComputeCtx` using `scratch` (0 heap allocs).
    """
    simd_prefix_sum_inplace(
        ctx, DisjointSpan(data), DisjointSpan(scratch), tile_size
    )
    keep(data)
    keep(scratch)


def simd_prefix_sum_inplace[
    dt: DType
](
    mut ctx: ComputeCtx,
    data: DisjointSpan[Scalar[dt]],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
):
    """Two-pass parallel in-place inclusive prefix sum over `ComputeCtx` & `DisjointSpan` (0 heap allocs).
    """
    var n = len(data)
    if n == 0:
        return
    var op = data.unsafe_ptr()
    var ip = op.unsafe_mut_cast[False]().unsafe_origin_cast[
        ImmUntrackedOrigin
    ]()
    var block_size = _compute_block_size[dt](n, tile_size, _PREFIX_MAX_BLOCKS)
    var num_blocks = ceildiv(n, block_size)
    if num_blocks <= 1:
        _ = _prefix_sum_inplace_range[dt](op, 0, n)
        keep(data)
        return
    var stack_sums = Array[Scalar[dt], _PREFIX_MAX_BLOCKS](fill=Scalar[dt](0))
    var bptr = Pointer(to=stack_sums[0]).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    _parallel_prefix_impl[dt, True](
        ctx, n, ip, op, bptr, block_size, num_blocks
    )
    keep(stack_sums)
    keep(data)


@inline(.always)
def simd_prefix_sum_inplace[
    dt: DType
](
    mut ctx: ComputeCtx,
    data: MutSpan[Scalar[dt], _],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
):
    """Two-pass parallel in-place inclusive prefix sum over `ComputeCtx` (0 heap allocs).
    """
    simd_prefix_sum_inplace(ctx, DisjointSpan(data), tile_size)
    keep(data)


def simd_prefix_sum_inplace[
    dt: DType
](
    mut rt: Runtime[...],
    data: DisjointSpan[Scalar[dt]],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
    shard_idx: Int = 0,
):
    """Two-pass parallel in-place inclusive prefix sum on `Runtime` over `DisjointSpan` (0 heap allocs).
    """
    var n = len(data)
    if n == 0:
        return
    var eff_tile = _align_tile_elems[dt](tile_size)
    if n <= eff_tile:
        simd_prefix_sum_inplace(data)
        return

    def _run(mut ctx: ComputeCtx) {imm data, imm eff_tile}:
        simd_prefix_sum_inplace(ctx, data, eff_tile)

    rt.compute(_run, shard_idx)
    keep(data)


@inline(.always)
def simd_prefix_sum_inplace[
    dt: DType
](
    mut rt: Runtime[...],
    data: MutSpan[Scalar[dt], _],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
    shard_idx: Int = 0,
):
    """Two-pass parallel in-place inclusive prefix sum on `Runtime` (0 heap allocs).
    """
    simd_prefix_sum_inplace(rt, DisjointSpan(data), tile_size, shard_idx)
    keep(data)


# ===-----------------------------------------------------------------------===#
# SIMD-Masked Predicated Compaction (`filter_span`, 4.3)
# ===-----------------------------------------------------------------------===#


def _filter_count_range[
    dt: DType,
    //,
    pred: def[width: SIMDLength](SIMD[dt, width]) thin -> SIMD[
        DType.bool, width
    ],
](sp: ImmPointer[Scalar[dt], ImmUntrackedOrigin], lo: Int, hi: Int) -> Int:
    comptime w = simd_width_of[dt]()
    var count = 0
    var i = lo
    while i + w <= hi:
        var v = sp.unsafe_load[width=w, invariant=True](i)
        var mask = pred[w](v)
        if mask.reduce_or():
            count += Int(
                mask.select(
                    SIMD[DType.uint32, w](1), SIMD[DType.uint32, w](0)
                ).reduce_add()
            )
        i += w
    while i < hi:
        var elem = sp[unsafe_offset=i]
        if pred[1](SIMD[dt, 1](elem))[0]:
            count += 1
        i += 1
    return count


def _filter_compact_range[
    dt: DType,
    //,
    pred: def[width: SIMDLength](SIMD[dt, width]) thin -> SIMD[
        DType.bool, width
    ],
](
    sp: ImmPointer[Scalar[dt], ImmUntrackedOrigin],
    lo: Int,
    hi: Int,
    dp: MutPointer[Scalar[dt], MutUntrackedOrigin],
    dst_start: Int,
    dst_cap: Int,
) -> Int:
    comptime w = simd_width_of[dt]()
    var out_idx = dst_start
    var i = lo
    while i + w <= hi:
        var v = sp.unsafe_load[width=w, invariant=True](i)
        var mask = pred[w](v)
        if mask.reduce_or():
            if mask.reduce_and():
                assert (
                    out_idx + w <= dst_cap
                ), "filter_span: dst buffer too small for compacted output"
                dp.unsafe_store(out_idx, v)
                out_idx += w
            else:
                var hits = Int(
                    mask.select(
                        SIMD[DType.uint32, w](1), SIMD[DType.uint32, w](0)
                    ).reduce_add()
                )
                assert (
                    out_idx + hits <= dst_cap
                ), "filter_span: dst buffer too small for compacted output"
                if out_idx + w <= dst_cap:
                    comptime for lane in range(w):
                        dp[unsafe_offset=out_idx] = v[lane]
                        out_idx += Int(mask[lane])
                else:
                    comptime for lane in range(w):
                        if mask[lane]:
                            dp[unsafe_offset=out_idx] = v[lane]
                            out_idx += 1
        i += w
    while i < hi:
        var elem = sp[unsafe_offset=i]
        if pred[1](SIMD[dt, 1](elem))[0]:
            assert (
                out_idx < dst_cap
            ), "filter_span: dst buffer too small for compacted output"
            dp[unsafe_offset=out_idx] = elem
            out_idx += 1
        i += 1
    return out_idx - dst_start


@fieldwise_init
struct _FilterCountTask[dt: DType](Copyable, Deinitable, Movable):
    var b_lo: Int
    var b_hi: Int
    var n: Int
    var block_size: Int
    var sp: ImmPointer[Scalar[Self.dt], ImmUntrackedOrigin]
    var counts: MutPointer[Int, MutUntrackedOrigin]


def _filter_count_step[
    dt: DType,
    //,
    pred: def[width: SIMDLength](SIMD[dt, width]) thin -> SIMD[
        DType.bool, width
    ],
](mut ctx: ComputeCtx, task: _FilterCountTask[dt]) -> Int:
    if task.b_hi - task.b_lo <= 1:
        var b = task.b_lo
        var lo = b * task.block_size
        var hi = min(lo + task.block_size, task.n)
        task.counts[unsafe_offset=b] = _filter_count_range[pred](
            task.sp, lo, hi
        )
        return 0
    var b_mid = task.b_lo + (task.b_hi - task.b_lo) // 2
    _ = ctx.join_recurse(
        _filter_count_step[pred],
        _FilterCountTask[dt](
            task.b_lo, b_mid, task.n, task.block_size, task.sp, task.counts
        ),
        _FilterCountTask[dt](
            b_mid, task.b_hi, task.n, task.block_size, task.sp, task.counts
        ),
    )
    return 0


@fieldwise_init
struct _FilterCompactTask[dt: DType](Copyable, Deinitable, Movable):
    var b_lo: Int
    var b_hi: Int
    var n: Int
    var block_size: Int
    var sp: ImmPointer[Scalar[Self.dt], ImmUntrackedOrigin]
    var dp: MutPointer[Scalar[Self.dt], MutUntrackedOrigin]
    var offsets: ImmPointer[Int, ImmUntrackedOrigin]
    var counts: ImmPointer[Int, ImmUntrackedOrigin]


def _filter_compact_step[
    dt: DType,
    //,
    pred: def[width: SIMDLength](SIMD[dt, width]) thin -> SIMD[
        DType.bool, width
    ],
](mut ctx: ComputeCtx, task: _FilterCompactTask[dt]) -> Int:
    if task.b_hi - task.b_lo <= 1:
        var b = task.b_lo
        var cnt = task.counts[unsafe_offset=b]
        if cnt <= 0:
            return 0
        var off = task.offsets[unsafe_offset=b]
        var lo = b * task.block_size
        var hi = min(lo + task.block_size, task.n)
        _ = _filter_compact_range[pred](
            task.sp,
            lo,
            hi,
            task.dp,
            off,
            off + cnt,
        )
        return 0
    var b_mid = task.b_lo + (task.b_hi - task.b_lo) // 2
    _ = ctx.join_recurse(
        _filter_compact_step[pred],
        _FilterCompactTask[dt](
            task.b_lo,
            b_mid,
            task.n,
            task.block_size,
            task.sp,
            task.dp,
            task.offsets,
            task.counts,
        ),
        _FilterCompactTask[dt](
            b_mid,
            task.b_hi,
            task.n,
            task.block_size,
            task.sp,
            task.dp,
            task.offsets,
            task.counts,
        ),
    )
    return 0


def filter_span[
    dt: DType,
    //,
    pred: def[width: SIMDLength](SIMD[dt, width]) thin -> SIMD[
        DType.bool, width
    ],
](src: Span[Scalar[dt], _], dst: MutSpan[Scalar[dt], _]) -> Int:
    """SIMD-masked predicated compaction from `src` into `dst`, returning compacted count (0 allocs).
    """
    var n = len(src)
    if n == 0:
        return 0
    var sp = (
        src.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUntrackedOrigin]()
    )
    var dp = dst.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var written = _filter_compact_range[pred](sp, 0, n, dp, 0, len(dst))
    keep(src)
    keep(dst)
    return written


@inline(.always)
def filter_span[
    dt: DType,
    //,
    pred: def[width: SIMDLength](SIMD[dt, width]) thin -> SIMD[
        DType.bool, width
    ],
](src: Span[Scalar[dt], _], dst: DisjointSpan[Scalar[dt]]) -> Int:
    """SIMD-masked predicated compaction from `src` into `DisjointSpan`, returning compacted count (0 allocs).
    """
    var n = len(src)
    if n == 0:
        return 0
    var sp = (
        src.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUntrackedOrigin]()
    )
    var written = _filter_compact_range[pred](
        sp, 0, n, dst.unsafe_ptr(), 0, len(dst)
    )
    keep(src)
    keep(dst)
    return written


def filter_span[
    dt: DType,
    //,
    pred: def[width: SIMDLength](SIMD[dt, width]) thin -> SIMD[
        DType.bool, width
    ],
](
    mut ctx: ComputeCtx,
    src: Span[Scalar[dt], _],
    dst: DisjointSpan[Scalar[dt]],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
) -> Int:
    """Two-pass parallel SIMD-masked compaction over `ComputeCtx` & `DisjointSpan` (0 allocs).
    """
    var n = len(src)
    if n == 0:
        return 0
    var sp = (
        src.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUntrackedOrigin]()
    )
    var block_size = _compute_block_size[dt](n, tile_size, _PREFIX_MAX_BLOCKS)
    var num_blocks = ceildiv(n, block_size)
    if num_blocks <= 1:
        var written = _filter_compact_range[pred](
            sp, 0, n, dst.unsafe_ptr(), 0, len(dst)
        )
        keep(src)
        keep(dst)
        return written
    var counts = Array[Int, _PREFIX_MAX_BLOCKS](fill=0)
    var offsets = Array[Int, _PREFIX_MAX_BLOCKS](fill=0)
    var cptr = Pointer(to=counts[0]).unsafe_origin_cast[MutUntrackedOrigin]()
    _ = _filter_count_step[pred](
        ctx, _FilterCountTask[dt](0, num_blocks, n, block_size, sp, cptr)
    )
    var total = 0
    for b in range(num_blocks):
        offsets[b] = total
        total += counts[b]
    assert total <= len(
        dst
    ), "filter_span: dst buffer too small for compacted output"
    if total > 0:
        var imm_offsets = (
            Pointer(to=offsets[0])
            .unsafe_origin_cast[MutUntrackedOrigin]()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUntrackedOrigin]()
        )
        var imm_counts = cptr.unsafe_mut_cast[False]().unsafe_origin_cast[
            ImmUntrackedOrigin
        ]()
        _ = _filter_compact_step[pred](
            ctx,
            _FilterCompactTask[dt](
                0,
                num_blocks,
                n,
                block_size,
                sp,
                dst.unsafe_ptr(),
                imm_offsets,
                imm_counts,
            ),
        )
    keep(counts)
    keep(offsets)
    keep(src)
    keep(dst)
    return total


@inline(.always)
def filter_span[
    dt: DType,
    //,
    pred: def[width: SIMDLength](SIMD[dt, width]) thin -> SIMD[
        DType.bool, width
    ],
](
    mut ctx: ComputeCtx,
    src: Span[Scalar[dt], _],
    dst: MutSpan[Scalar[dt], _],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
) -> Int:
    """Two-pass parallel SIMD-masked compaction over `ComputeCtx` (0 allocs)."""
    var written = filter_span[pred](ctx, src, DisjointSpan(dst), tile_size)
    keep(dst)
    return written


def filter_span[
    dt: DType,
    //,
    pred: def[width: SIMDLength](SIMD[dt, width]) thin -> SIMD[
        DType.bool, width
    ],
](
    mut rt: Runtime[...],
    src: Span[Scalar[dt], _],
    dst: DisjointSpan[Scalar[dt]],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
    shard_idx: Int = 0,
) -> Int:
    """Two-pass parallel SIMD-masked compaction on `Runtime` over `DisjointSpan` (0 allocs).
    """
    var n = len(src)
    if n == 0:
        return 0
    var eff_tile = _align_tile_elems[dt](tile_size)
    if n <= eff_tile:
        return filter_span[pred](src, dst)
    var in_span = Span[Scalar[dt], ImmUntrackedOrigin](
        unsafe_ptr=src.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUntrackedOrigin](),
        length=n,
    )

    def _run(mut ctx: ComputeCtx) {imm in_span, imm dst, imm eff_tile} -> Int:
        return filter_span[pred](ctx, in_span, dst, eff_tile)

    var written = rt.compute(_run, shard_idx)
    keep(src)
    keep(dst)
    return written


@inline(.always)
def filter_span[
    dt: DType,
    //,
    pred: def[width: SIMDLength](SIMD[dt, width]) thin -> SIMD[
        DType.bool, width
    ],
](
    mut rt: Runtime[...],
    src: Span[Scalar[dt], _],
    dst: MutSpan[Scalar[dt], _],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
    shard_idx: Int = 0,
) -> Int:
    """Two-pass parallel SIMD-masked compaction on `Runtime` (0 allocs)."""
    var written = filter_span[pred](
        rt, src, DisjointSpan(dst), tile_size, shard_idx
    )
    keep(dst)
    return written


# ===-----------------------------------------------------------------------===#
# Single-Pass Parallel L2-Norm (`simd_l2_norm`, 4.3)
# ===-----------------------------------------------------------------------===#


def _sum_sq_range[
    dt: DType
](ptr: ImmPointer[Scalar[dt], ImmUntrackedOrigin], lo: Int, hi: Int) -> Float64:
    comptime assert (
        dt.is_floating_point()
    ), "simd_l2_norm requires a floating-point dtype"
    var n = hi - lo
    if n <= 0:
        return 0.0
    comptime w = simd_width_of[dt]()
    var acc0 = SIMD[DType.float64, w](0.0)
    var acc1 = SIMD[DType.float64, w](0.0)
    var acc2 = SIMD[DType.float64, w](0.0)
    var acc3 = SIMD[DType.float64, w](0.0)
    var i = lo
    var step4 = w * 4
    while i + step4 <= hi:
        var v0 = ptr.unsafe_load[width=w, invariant=True](i).cast[
            DType.float64
        ]()
        var v1 = ptr.unsafe_load[width=w, invariant=True](i + w).cast[
            DType.float64
        ]()
        var v2 = ptr.unsafe_load[width=w, invariant=True](i + w * 2).cast[
            DType.float64
        ]()
        var v3 = ptr.unsafe_load[width=w, invariant=True](i + w * 3).cast[
            DType.float64
        ]()
        acc0 = v0.fma(v0, acc0)
        acc1 = v1.fma(v1, acc1)
        acc2 = v2.fma(v2, acc2)
        acc3 = v3.fma(v3, acc3)
        i += step4
    acc0 = (acc0 + acc1) + (acc2 + acc3)
    while i + w <= hi:
        var v = ptr.unsafe_load[width=w, invariant=True](i).cast[
            DType.float64
        ]()
        acc0 = v.fma(v, acc0)
        i += w
    var total = acc0.reduce_add()
    while i < hi:
        var x = Float64(ptr[unsafe_offset=i])
        total = x * x + total
        i += 1
    return total


@fieldwise_init
struct _SumSqRangeTask[dt: DType](Copyable, Deinitable, Movable):
    var lo: Int
    var hi: Int
    var p: ImmPointer[Scalar[Self.dt], ImmUntrackedOrigin]
    var tile: Int


def _sum_sq_range_step[
    dt: DType
](mut c: ComputeCtx, r: _SumSqRangeTask[dt]) -> Float64:
    if r.hi - r.lo <= r.tile:
        return _sum_sq_range[dt](r.p, r.lo, r.hi)
    var mid = r.lo + ((r.hi - r.lo) // 2)
    var pair = c.join_recurse(
        _sum_sq_range_step[dt],
        _SumSqRangeTask[dt](r.lo, mid, r.p, r.tile),
        _SumSqRangeTask[dt](mid, r.hi, r.p, r.tile),
    )
    return pair[0] + pair[1]


def simd_l2_norm[dt: DType](data: ImmSpan[Scalar[dt], _]) -> Scalar[dt]:
    """Single-pass 4x-unrolled FMA SIMD L2-norm `sqrt(sum(x[i]^2))` (0 allocs).
    """
    comptime assert (
        dt.is_floating_point()
    ), "simd_l2_norm requires a floating-point dtype"
    var n = len(data)
    if n == 0:
        return Scalar[dt](0)
    var ptr = data.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
    var sum_sq = _sum_sq_range[dt](ptr, 0, n)
    keep(data)
    return sqrt(sum_sq).cast[dt]()


@inline(.always)
def simd_l2_norm[dt: DType](data: DisjointSpan[Scalar[dt]]) -> Scalar[dt]:
    """Single-pass 4x-unrolled FMA SIMD L2-norm over `DisjointSpan` (0 allocs).
    """
    comptime assert (
        dt.is_floating_point()
    ), "simd_l2_norm requires a floating-point dtype"
    var n = len(data)
    if n == 0:
        return Scalar[dt](0)
    var ptr = (
        data.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUntrackedOrigin]()
    )
    var sum_sq = _sum_sq_range[dt](ptr, 0, n)
    keep(data)
    return sqrt(sum_sq).cast[dt]()


def simd_l2_norm[
    dt: DType
](
    mut ctx: ComputeCtx,
    data: ImmSpan[Scalar[dt], _],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
) -> Scalar[dt]:
    """Single-pass parallel FMA SIMD L2-norm over `ComputeCtx` (0 allocs)."""
    comptime assert (
        dt.is_floating_point()
    ), "simd_l2_norm requires a floating-point dtype"
    var n = len(data)
    if n == 0:
        return Scalar[dt](0)
    var ptr = data.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
    var eff_tile = _align_tile_elems[dt](tile_size)
    var sum_sq: Float64
    if n <= eff_tile:
        sum_sq = _sum_sq_range[dt](ptr, 0, n)
    else:
        sum_sq = _sum_sq_range_step[dt](
            ctx, _SumSqRangeTask[dt](0, n, ptr, eff_tile)
        )
    keep(data)
    return sqrt(sum_sq).cast[dt]()


def simd_l2_norm[
    dt: DType
](
    mut ctx: ComputeCtx,
    data: DisjointSpan[Scalar[dt]],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
) -> Scalar[dt]:
    """Single-pass parallel FMA SIMD L2-norm over `ComputeCtx` & `DisjointSpan` (0 allocs).
    """
    comptime assert (
        dt.is_floating_point()
    ), "simd_l2_norm requires a floating-point dtype"
    var n = len(data)
    if n == 0:
        return Scalar[dt](0)
    var ptr = (
        data.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUntrackedOrigin]()
    )
    var eff_tile = _align_tile_elems[dt](tile_size)
    var sum_sq: Float64
    if n <= eff_tile:
        sum_sq = _sum_sq_range[dt](ptr, 0, n)
    else:
        sum_sq = _sum_sq_range_step[dt](
            ctx, _SumSqRangeTask[dt](0, n, ptr, eff_tile)
        )
    keep(data)
    return sqrt(sum_sq).cast[dt]()


def simd_l2_norm[
    dt: DType
](
    mut rt: Runtime[...],
    data: ImmSpan[Scalar[dt], _],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
    shard_idx: Int = 0,
) -> Scalar[dt]:
    """Single-pass parallel FMA SIMD L2-norm on `Runtime` (0 allocs)."""
    comptime assert (
        dt.is_floating_point()
    ), "simd_l2_norm requires a floating-point dtype"
    var n = len(data)
    if n == 0:
        return Scalar[dt](0)
    var eff_tile = _align_tile_elems[dt](tile_size)
    if n <= eff_tile:
        return simd_l2_norm(data)
    var in_span = Span[Scalar[dt], ImmUntrackedOrigin](
        unsafe_ptr=data.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin](),
        length=n,
    )

    def _run(mut ctx: ComputeCtx) {imm in_span, imm eff_tile} -> Scalar[dt]:
        return simd_l2_norm(ctx, in_span, eff_tile)

    var res = rt.compute(_run, shard_idx)
    keep(data)
    return res


def simd_l2_norm[
    dt: DType
](
    mut rt: Runtime[...],
    data: DisjointSpan[Scalar[dt]],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
    shard_idx: Int = 0,
) -> Scalar[dt]:
    """Single-pass parallel FMA SIMD L2-norm on `Runtime` over `DisjointSpan` (0 allocs).
    """
    comptime assert (
        dt.is_floating_point()
    ), "simd_l2_norm requires a floating-point dtype"
    var n = len(data)
    if n == 0:
        return Scalar[dt](0)
    var eff_tile = _align_tile_elems[dt](tile_size)
    if n <= eff_tile:
        return simd_l2_norm(data)

    def _run(mut ctx: ComputeCtx) {imm data, imm eff_tile} -> Scalar[dt]:
        return simd_l2_norm(ctx, data, eff_tile)

    var res = rt.compute(_run, shard_idx)
    keep(data)
    return res


# ===-----------------------------------------------------------------------===#
# Parallel Chan/Welford Variance (`WelfordState`, `simd_welford_stats`,
# `simd_variance_welford`, 4.3)
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct WelfordState(Copyable, Defaultable, Movable, TrivialRegisterPassable):
    """Numerically stable Chan/Welford `(count, mean, m2)` accumulator in `Float64`.
    """

    var count: Int
    var mean: Float64
    var m2: Float64

    @inline(.always)
    def __init__(out self):
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    @staticmethod
    @inline(.always)
    def merge(a: WelfordState, b: WelfordState) -> WelfordState:
        """Chan's parallel Welford merge of two disjoint `(count, mean, m2)` states.
        """
        if a.count == 0:
            return b
        if b.count == 0:
            return a
        var total = a.count + b.count
        var na = Float64(a.count)
        var nb = Float64(b.count)
        var nt = Float64(total)
        var delta = b.mean - a.mean
        var mean: Float64
        if a.count >= b.count:
            mean = a.mean + delta * (nb / nt)
        else:
            mean = b.mean - delta * (na / nt)
        var m2 = a.m2 + b.m2 + (delta * delta) * ((na / nt) * nb)
        return WelfordState(total, mean, m2)

    @inline(.always)
    def variance(self, sample: Bool = False) -> Float64:
        """Returns population (`sample=False`) or sample (`sample=True`) variance.
        """
        var denom = self.count - 1 if sample else self.count
        if denom <= 0:
            return 0.0
        return self.m2 / Float64(denom)

    @inline(.always)
    def stddev(self, sample: Bool = False) -> Float64:
        """Returns population (`sample=False`) or sample (`sample=True`) standard deviation.
        """
        return sqrt(self.variance(sample))


def _welford_range[
    dt: DType
](
    ptr: ImmPointer[Scalar[dt], ImmUntrackedOrigin], lo: Int, hi: Int
) -> WelfordState:
    if hi <= lo:
        return WelfordState()
    comptime w = simd_width_of[dt]()
    var lane_mean = SIMD[DType.float64, w](0.0)
    var lane_m2 = SIMD[DType.float64, w](0.0)
    var lane_count = 0
    var i = lo
    while i + w <= hi:
        var x = ptr.unsafe_load[width=w, invariant=True](i).cast[
            DType.float64
        ]()
        lane_count += 1
        var inv_k = 1.0 / Float64(lane_count)
        var delta = x - lane_mean
        lane_mean += delta * inv_k
        var delta2 = x - lane_mean
        lane_m2 = delta.fma(delta2, lane_m2)
        i += w

    var acc = WelfordState()
    if lane_count > 0:
        acc = WelfordState(lane_count, lane_mean[0], lane_m2[0])
        comptime for lane in range(1, w):
            acc = WelfordState.merge(
                acc, WelfordState(lane_count, lane_mean[lane], lane_m2[lane])
            )

    while i < hi:
        var x = Float64(ptr[unsafe_offset=i])
        acc.count += 1
        var delta = x - acc.mean
        acc.mean += delta / Float64(acc.count)
        var delta2 = x - acc.mean
        acc.m2 += delta * delta2
        i += 1
    return acc


@fieldwise_init
struct _WelfordRangeTask[dt: DType](Copyable, Deinitable, Movable):
    var lo: Int
    var hi: Int
    var p: ImmPointer[Scalar[Self.dt], ImmUntrackedOrigin]
    var tile: Int


def _welford_range_step[
    dt: DType
](mut c: ComputeCtx, r: _WelfordRangeTask[dt]) -> WelfordState:
    if r.hi - r.lo <= r.tile:
        return _welford_range[dt](r.p, r.lo, r.hi)
    var mid = r.lo + ((r.hi - r.lo) // 2)
    var pair = c.join_recurse(
        _welford_range_step[dt],
        _WelfordRangeTask[dt](r.lo, mid, r.p, r.tile),
        _WelfordRangeTask[dt](mid, r.hi, r.p, r.tile),
    )
    return WelfordState.merge(pair[0], pair[1])


def simd_welford_stats[dt: DType](data: ImmSpan[Scalar[dt], _]) -> WelfordState:
    """Single-pass SIMD-lane Welford `(count, mean, m2)` reduction (0 allocs).
    """
    var ptr = data.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
    var res = _welford_range[dt](ptr, 0, len(data))
    keep(data)
    return res


@inline(.always)
def simd_welford_stats[
    dt: DType
](data: DisjointSpan[Scalar[dt]]) -> WelfordState:
    """Single-pass SIMD-lane Welford `(count, mean, m2)` reduction over `DisjointSpan` (0 allocs).
    """
    var ptr = (
        data.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUntrackedOrigin]()
    )
    var res = _welford_range[dt](ptr, 0, len(data))
    keep(data)
    return res


def simd_welford_stats[
    dt: DType
](
    mut ctx: ComputeCtx,
    data: ImmSpan[Scalar[dt], _],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
) -> WelfordState:
    """Parallel tree-merge Chan/Welford `(count, mean, m2)` reduction over `ComputeCtx` (0 allocs).
    """
    var n = len(data)
    if n == 0:
        return WelfordState()
    var ptr = data.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin]()
    var eff_tile = _align_tile_elems[dt](tile_size)
    var out: WelfordState
    if n <= eff_tile:
        out = _welford_range[dt](ptr, 0, n)
    else:
        out = _welford_range_step[dt](
            ctx, _WelfordRangeTask[dt](0, n, ptr, eff_tile)
        )
    keep(data)
    return out


def simd_welford_stats[
    dt: DType
](
    mut ctx: ComputeCtx,
    data: DisjointSpan[Scalar[dt]],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
) -> WelfordState:
    """Parallel tree-merge Chan/Welford `(count, mean, m2)` reduction over `ComputeCtx` & `DisjointSpan` (0 allocs).
    """
    var n = len(data)
    if n == 0:
        return WelfordState()
    var ptr = (
        data.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUntrackedOrigin]()
    )
    var eff_tile = _align_tile_elems[dt](tile_size)
    var out: WelfordState
    if n <= eff_tile:
        out = _welford_range[dt](ptr, 0, n)
    else:
        out = _welford_range_step[dt](
            ctx, _WelfordRangeTask[dt](0, n, ptr, eff_tile)
        )
    keep(data)
    return out


def simd_welford_stats[
    dt: DType
](
    mut rt: Runtime[...],
    data: ImmSpan[Scalar[dt], _],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
    shard_idx: Int = 0,
) -> WelfordState:
    """Parallel tree-merge Chan/Welford `(count, mean, m2)` reduction on `Runtime` (0 allocs).
    """
    var n = len(data)
    if n == 0:
        return WelfordState()
    var eff_tile = _align_tile_elems[dt](tile_size)
    if n <= eff_tile:
        return simd_welford_stats(data)
    var in_span = Span[Scalar[dt], ImmUntrackedOrigin](
        unsafe_ptr=data.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin](),
        length=n,
    )

    def _run(mut ctx: ComputeCtx) {imm in_span, imm eff_tile} -> WelfordState:
        return simd_welford_stats(ctx, in_span, eff_tile)

    var res = rt.compute(_run, shard_idx)
    keep(data)
    return res


def simd_welford_stats[
    dt: DType
](
    mut rt: Runtime[...],
    data: DisjointSpan[Scalar[dt]],
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
    shard_idx: Int = 0,
) -> WelfordState:
    """Parallel tree-merge Chan/Welford `(count, mean, m2)` reduction on `Runtime` over `DisjointSpan` (0 allocs).
    """
    var n = len(data)
    if n == 0:
        return WelfordState()
    var eff_tile = _align_tile_elems[dt](tile_size)
    if n <= eff_tile:
        return simd_welford_stats(data)

    def _run(mut ctx: ComputeCtx) {imm data, imm eff_tile} -> WelfordState:
        return simd_welford_stats(ctx, data, eff_tile)

    var res = rt.compute(_run, shard_idx)
    keep(data)
    return res


@inline(.always)
def simd_variance_welford[
    dt: DType
](data: ImmSpan[Scalar[dt], _], sample: Bool = False) -> Float64:
    """Numerically stable Welford variance (population if `sample=False`, sample if `True`; 0 allocs).
    """
    return simd_welford_stats(data).variance(sample)


@inline(.always)
def simd_variance_welford[
    dt: DType
](data: DisjointSpan[Scalar[dt]], sample: Bool = False) -> Float64:
    """Numerically stable Welford variance over `DisjointSpan` (0 allocs)."""
    return simd_welford_stats(data).variance(sample)


@inline(.always)
def simd_variance_welford[
    dt: DType
](
    mut ctx: ComputeCtx,
    data: ImmSpan[Scalar[dt], _],
    sample: Bool = False,
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
) -> Float64:
    """Parallel Chan/Welford variance over `ComputeCtx` (0 allocs)."""
    return simd_welford_stats(ctx, data, tile_size).variance(sample)


@inline(.always)
def simd_variance_welford[
    dt: DType
](
    mut ctx: ComputeCtx,
    data: DisjointSpan[Scalar[dt]],
    sample: Bool = False,
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
) -> Float64:
    """Parallel Chan/Welford variance over `ComputeCtx` & `DisjointSpan` (0 allocs).
    """
    return simd_welford_stats(ctx, data, tile_size).variance(sample)


@inline(.always)
def simd_variance_welford[
    dt: DType
](
    mut rt: Runtime[...],
    data: ImmSpan[Scalar[dt], _],
    sample: Bool = False,
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
    shard_idx: Int = 0,
) -> Float64:
    """Parallel Chan/Welford variance on `Runtime` (0 allocs)."""
    return simd_welford_stats(rt, data, tile_size, shard_idx).variance(sample)


@inline(.always)
def simd_variance_welford[
    dt: DType
](
    mut rt: Runtime[...],
    data: DisjointSpan[Scalar[dt]],
    sample: Bool = False,
    tile_size: Int = DEFAULT_SIMD_TILE_SIZE,
    shard_idx: Int = 0,
) -> Float64:
    """Parallel Chan/Welford variance on `Runtime` over `DisjointSpan` (0 allocs).
    """
    return simd_welford_stats(rt, data, tile_size, shard_idx).variance(sample)


# ===-----------------------------------------------------------------------===#
# SIMD Byte-Scan Primitives (`memchr`, `find_crlf`, `find_crlf_crlf`,
# `ascii_to_lower_inplace`, 4.3)
# ===-----------------------------------------------------------------------===#


def memchr(data: Span[UInt8, _], needle: UInt8) -> Int:
    """SIMD byte scan returning first index of `needle` in `data`, or `-1` (0 allocs).
    """
    var n = len(data)
    if n == 0:
        return -1
    var ptr = (
        data.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUntrackedOrigin]()
    )
    comptime w = simd_width_of[DType.uint8]()
    var target = SIMD[DType.uint8, w](needle)
    var i = 0
    while i + w <= n:
        var chunk = ptr.unsafe_load[width=w, invariant=True](i)
        var eq = chunk.eq(target)
        if eq.reduce_or():
            for lane in range(w):
                if eq[lane]:
                    keep(data)
                    return i + lane
        i += w
    while i < n:
        if ptr[unsafe_offset=i] == needle:
            keep(data)
            return i
        i += 1
    keep(data)
    return -1


def find_crlf(data: Span[UInt8, _]) -> Int:
    """SIMD scan returning first index of `\\r\\n` in `data`, or `-1` (0 allocs).
    """
    var n = len(data)
    if n < 2:
        return -1
    var ptr = (
        data.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUntrackedOrigin]()
    )
    comptime w = simd_width_of[DType.uint8]()
    var cr_v = SIMD[DType.uint8, w](UInt8(13))
    var lf_v = SIMD[DType.uint8, w](UInt8(10))
    var limit = n - 1
    var i = 0
    while i + w <= limit:
        var c0 = ptr.unsafe_load[width=w, invariant=True](i)
        var c1 = ptr.unsafe_load[width=w, invariant=True](i + 1)
        var hit = c0.eq(cr_v) & c1.eq(lf_v)
        if hit.reduce_or():
            for lane in range(w):
                if hit[lane]:
                    keep(data)
                    return i + lane
        i += w
    while i < limit:
        if ptr[unsafe_offset=i] == UInt8(13) and ptr[
            unsafe_offset=i + 1
        ] == UInt8(10):
            keep(data)
            return i
        i += 1
    keep(data)
    return -1


def find_crlf_crlf(data: Span[UInt8, _]) -> Int:
    """SIMD scan returning first index of HTTP header end `\\r\\n\\r\\n`, or `-1` (0 allocs).
    """
    var n = len(data)
    if n < 4:
        return -1
    var ptr = (
        data.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUntrackedOrigin]()
    )
    comptime w = simd_width_of[DType.uint8]()
    var cr_v = SIMD[DType.uint8, w](UInt8(13))
    var lf_v = SIMD[DType.uint8, w](UInt8(10))
    var limit = n - 3
    var i = 0
    while i + w <= limit:
        var c0 = ptr.unsafe_load[width=w, invariant=True](i)
        var c1 = ptr.unsafe_load[width=w, invariant=True](i + 1)
        var hit0 = c0.eq(cr_v) & c1.eq(lf_v)
        if hit0.reduce_or():
            var c2 = ptr.unsafe_load[width=w, invariant=True](i + 2)
            var c3 = ptr.unsafe_load[width=w, invariant=True](i + 3)
            var hit = hit0 & c2.eq(cr_v) & c3.eq(lf_v)
            if hit.reduce_or():
                for lane in range(w):
                    if hit[lane]:
                        keep(data)
                        return i + lane
        i += w
    while i < limit:
        if (
            ptr[unsafe_offset=i] == UInt8(13)
            and ptr[unsafe_offset=i + 1] == UInt8(10)
            and ptr[unsafe_offset=i + 2] == UInt8(13)
            and ptr[unsafe_offset=i + 3] == UInt8(10)
        ):
            keep(data)
            return i
        i += 1
    keep(data)
    return -1


def ascii_to_lower_inplace(data: MutSpan[UInt8, _]):
    """Branchless SIMD ASCII uppercase -> lowercase conversion in-place (0 allocs).
    """
    var n = len(data)
    if n == 0:
        return
    var ptr = data.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    comptime w = simd_width_of[DType.uint8]()

    @inline(.always)
    def _body[width: Int](idx: Int) {imm ptr}:
        var v = ptr.unsafe_load[width=width](idx)
        var is_upper = v.ge(SIMD[DType.uint8, width](UInt8(65))) & v.le(
            SIMD[DType.uint8, width](UInt8(90))
        )
        var lowered = is_upper.select(
            v | SIMD[DType.uint8, width](UInt8(32)), v
        )
        ptr.unsafe_store(idx, lowered)

    vectorize[w, unroll_factor=_SIMD_UNROLL](n, _body)
    keep(data)
