"""Cache-tiled, 4x-unrolled, register-fused parallel SIMD execution over Perno's Heartbeat pool.

Provides:
  - `ParSpanStage` / `par_span` (`10.8` 4x unrolled vectorize, `invariant=True` loads,
    128B-aligned split boundaries, coarse fork chunking)
  - Multi-input `ZipSpanStage` / `zip_with` & `axpy` (`4.3`)
  - Register-fused reductions (`simd_sum`, `simd_min`, `simd_max`, `simd_dot`)
    and inclusive prefix scan (`simd_prefix_sum`, `simd_prefix_sum_inplace`, `4.3`)
  - SIMD byte-scan kernels (`memchr`, `find_crlf`, `find_crlf_crlf`,
    `ascii_to_lower_inplace`, `4.3`)
"""

from std.algorithm import vectorize
from std.benchmark import keep
from std.collections import ImmSpan, List, MutSpan, Span
from std.math import ceildiv
from std.memory import ImmPointer, Pointer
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
    comptime w = simd_width_of[dt]()
    var carry = Scalar[dt](0)
    var i = 0
    while i + w <= n:
        var v = ip.unsafe_load[width=w, invariant=True](i)
        # In-register Hillis-Steele log2(w) prefix scan!
        comptime shift_max = w
        var cur = v
        comptime for step in range(8):
            comptime off = 1 << step
            comptime if off < shift_max:
                cur = cur + cur.shift_right[off]()
        cur = cur + SIMD[dt, w](carry)
        op.unsafe_store(i, cur)
        carry = cur[w - 1]
        i += w
    while i < n:
        carry += ip[unsafe_offset=i]
        op[unsafe_offset=i] = carry
        i += 1
    keep(inp)
    keep(outp)


def simd_prefix_sum_inplace[dt: DType](data: MutSpan[Scalar[dt], _]):
    """Zero-allocation in-place inclusive prefix sum."""
    var n = len(data)
    if n == 0:
        return
    var p = data.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    comptime w = simd_width_of[dt]()
    var carry = Scalar[dt](0)
    var i = 0
    while i + w <= n:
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
    while i < n:
        carry += p[unsafe_offset=i]
        p[unsafe_offset=i] = carry
        i += 1
    keep(data)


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
