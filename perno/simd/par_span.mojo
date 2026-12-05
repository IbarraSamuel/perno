"""Cache-tiled, register-fused parallel SIMD span execution over Perno's Heartbeat pool.

Provides `ParSpanStage` and `par_span`, executing `SimdKernel` chains directly
over Perno's `DisjointSpan[T]`, `ComputeCtx`, and `Runtime.parallel_for_chunks`
(automatically inheriting Perno's Apple Silicon P-core QoS and Linux affinity,
with zero ambient TLS and zero heap allocations on all `Span` / `MutSpan` /
`DisjointSpan` paths).
"""

from std.algorithm import vectorize
from std.benchmark import keep
from std.collections import ImmSpan, List, MutSpan, Span
from std.math import ceildiv
from std.memory import ImmPointer, Pointer

from perno.sched.heartbeat import ComputeCtx, DisjointSpan
from perno.sched.runtime import Runtime
from perno.simd.kernels import FusedSimd, SimdKernel, simd_kernel_width


comptime DEFAULT_SIMD_TILE_SIZE: Int = 4096
"""Default elements per cache-resident tile (16 KiB/stream for Float32, 32 KiB for Float64)."""


# ===-----------------------------------------------------------------------===#
# Single-Tile Register-Fused SIMD Loops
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
    # Snapshot kernel into a fresh local value so LLVM proves non-aliasing with
    # `out_ptr` and hoists all scalar kernel constants into SIMD registers even
    # when invoked via a worker's `kernel_ptr`.
    var local_k = kernel.copy()
    var out_ptr = out_tile.unsafe_ptr()
    comptime simd_w = simd_kernel_width[K]()

    @inline(.always)
    def vec_body[width: Int](idx: Int) {imm local_k, imm in_ptr, imm out_ptr}:
        var v = in_ptr.unsafe_load[width=width, invariant=False](idx)
        out_ptr.unsafe_store(idx, local_k.apply[width](v))

    vectorize[simd_w](n, vec_body)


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

    vectorize[simd_w](n, vec_body)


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


# ===-----------------------------------------------------------------------===#
# ParSpanStage & par_span
# ===-----------------------------------------------------------------------===#


struct ParSpanStage[K: SimdKernel](Copyable, Movable):
    """Cache-tiled, register-fused SIMD parallel span stage over Perno Heartbeat.

    Partitions `[0, n)` into `tile_size` cache-resident tiles, running
    `std.algorithm.vectorize[simd_kernel_width[K]()]` inside each tile with
    zero intermediate allocations. Supports:
      - Zero-copy out-of-place `ImmSpan -> MutSpan` / `DisjointSpan` (including
        dtype-changing `CastSimd` chains)
      - Zero-copy in-place `MutSpan` / `DisjointSpan` (when `K.dtype == K.out_dtype`)
      - Convenient `List` out-of-place and in-place overloads
      - Sequential inline execution, direct `ComputeCtx` Heartbeat execution,
        and `Runtime.parallel_for_chunks` multi-core P-core execution
      - Register-fused chaining of stages via `stage1 | stage2`

    Parameters:
        K: Elementwise `SimdKernel` type.
    """

    comptime in_dtype: DType = Self.K.dtype
    """Input element `DType`."""
    comptime out_dtype: DType = Self.K.out_dtype
    """Output element `DType`."""

    var kernel: Self.K
    """Elementwise SIMD kernel evaluated across every cache tile."""
    var tile_size: Int
    """Maximum number of elements per cache-resident tile."""

    @inline(.always)
    def __init__(
        out self, var kernel: Self.K, tile_size: Int = DEFAULT_SIMD_TILE_SIZE
    ):
        """Initialize a `ParSpanStage` with `kernel` and cache `tile_size`.

        Args:
            kernel: Elementwise SIMD kernel to move into this stage.
            tile_size: Maximum elements per tile (`<= 0` defaults to
                `DEFAULT_SIMD_TILE_SIZE`).
        """
        self.kernel = kernel^
        self.tile_size = tile_size if tile_size > 0 else DEFAULT_SIMD_TILE_SIZE

    @inline(.always)
    def _effective_tile_size(self) -> Int:
        return self.tile_size if self.tile_size > 0 else DEFAULT_SIMD_TILE_SIZE

    @inline(.always)
    def __or__[
        K2: SimdKernel
    ](self, other: ParSpanStage[K2]) -> ParSpanStage[FusedSimd[Self.K, K2]]:
        """Register-fuse two `ParSpanStage` instances into a single-pass stage.
        """
        comptime assert Self.K.out_dtype == K2.dtype, (
            "ParSpanStage `|` dtype mismatch: upstream out_dtype must equal"
            " downstream dtype"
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
        """Apply `self.kernel` sequentially from `inp` into `outp` (0 allocs).
        """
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
        """Apply `self.kernel` sequentially from `inp` into `outp` (0 allocs).
        """
        self.apply_disjoint(inp, DisjointSpan(outp))
        keep(outp)

    def run_disjoint(
        self,
        mut ctx: ComputeCtx,
        inp: ImmSpan[Scalar[Self.K.dtype], _],
        outp: DisjointSpan[Scalar[Self.K.out_dtype]],
    ):
        """Apply `self.kernel` in parallel over `ComputeCtx` into `outp` (0 allocs).
        """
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
        """Apply `self.kernel` in parallel over `ComputeCtx` from `inp` into `outp` (0 allocs).
        """
        self.run_disjoint(ctx, inp, DisjointSpan(outp))
        keep(outp)

    def run_disjoint(
        self,
        mut rt: Runtime[...],
        inp: ImmSpan[Scalar[Self.K.dtype], _],
        outp: DisjointSpan[Scalar[Self.K.out_dtype]],
        shard_idx: Int = 0,
    ):
        """Apply `self.kernel` in parallel via `Runtime.parallel_for_chunks` (0 allocs).
        """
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

        rt.parallel_for_chunks(0, num_tiles, 1, _run_tiles, shard_idx)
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
        """Apply `self.kernel` in parallel on `Runtime` from `inp` into `outp` (0 allocs).
        """
        self.run_disjoint(rt, inp, DisjointSpan(outp), shard_idx)
        keep(outp)

    # ----------------------------------------------------------------------- #
    # In-place zero-copy MutSpan / DisjointSpan APIs (K.dtype == K.out_dtype)
    # ----------------------------------------------------------------------- #

    def apply_disjoint_inplace(
        self,
        data: DisjointSpan[Scalar[Self.K.dtype]],
    ) where Self.K.dtype == Self.K.out_dtype:
        """Apply `self.kernel` sequentially in-place over `data` (0 allocs)."""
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
        """Apply `self.kernel` sequentially in-place over `data` (0 allocs)."""
        self.apply_disjoint_inplace(DisjointSpan(data))
        keep(data)

    def run_disjoint_inplace(
        self,
        mut ctx: ComputeCtx,
        data: DisjointSpan[Scalar[Self.K.dtype]],
    ) where Self.K.dtype == Self.K.out_dtype:
        """Apply `self.kernel` in parallel in-place over `ComputeCtx` (0 allocs).
        """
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
        """Apply `self.kernel` in parallel in-place over `ComputeCtx` (0 allocs).
        """
        self.run_disjoint_inplace(ctx, DisjointSpan(data))
        keep(data)

    def run_disjoint_inplace(
        self,
        mut rt: Runtime[...],
        data: DisjointSpan[Scalar[Self.K.dtype]],
        shard_idx: Int = 0,
    ) where Self.K.dtype == Self.K.out_dtype:
        """Apply `self.kernel` in parallel in-place via `Runtime.parallel_for_chunks` (0 allocs).
        """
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

        rt.parallel_for_chunks(0, num_tiles, 1, _run_tiles, shard_idx)
        keep(data)
        keep(self)

    @inline(.always)
    def run_inplace(
        self,
        mut rt: Runtime[...],
        data: MutSpan[Scalar[Self.K.dtype], _],
        shard_idx: Int = 0,
    ) where Self.K.dtype == Self.K.out_dtype:
        """Apply `self.kernel` in parallel in-place on `Runtime` (0 allocs)."""
        self.run_disjoint_inplace(rt, DisjointSpan(data), shard_idx)
        keep(data)

    # ----------------------------------------------------------------------- #
    # Convenient List overloads (out-of-place & in-place)
    # ----------------------------------------------------------------------- #

    def apply(
        self, inp: List[Scalar[Self.K.dtype]]
    ) -> List[Scalar[Self.K.out_dtype]]:
        """Execute `self.kernel` sequentially on `inp`, returning a new `List`.
        """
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
        """Convenience callable forwarding to `self.apply(inp)`."""
        return self.apply(inp)

    def run(
        self, mut ctx: ComputeCtx, inp: List[Scalar[Self.K.dtype]]
    ) -> List[Scalar[Self.K.out_dtype]]:
        """Execute `self.kernel` in parallel on `ComputeCtx`, returning a new `List`.
        """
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
        """Execute `self.kernel` in parallel on `Runtime`, returning a new `List`.
        """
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
        """Execute `self.kernel` sequentially in-place on `data`."""
        self.apply_inplace(MutSpan(data))

    @inline(.always)
    def run_inplace(
        self, mut ctx: ComputeCtx, mut data: List[Scalar[Self.K.dtype]]
    ) where Self.K.dtype == Self.K.out_dtype:
        """Execute `self.kernel` in parallel in-place on `ComputeCtx` over `data`.
        """
        self.run_inplace(ctx, MutSpan(data))

    @inline(.always)
    def run_inplace(
        self,
        mut rt: Runtime[...],
        mut data: List[Scalar[Self.K.dtype]],
        shard_idx: Int = 0,
    ) where Self.K.dtype == Self.K.out_dtype:
        """Execute `self.kernel` in parallel in-place on `Runtime` over `data`.
        """
        self.run_inplace(rt, MutSpan(data), shard_idx)


@inline(.always)
def par_span[
    K: SimdKernel
](kernel: K, tile_size: Int = DEFAULT_SIMD_TILE_SIZE) -> ParSpanStage[K]:
    """Create a cache-tiled `ParSpanStage` wrapping `kernel`.

    Parameters:
        K: Elementwise `SimdKernel` type.

    Args:
        kernel: Elementwise SIMD kernel instance (or `FusedSimd` chain).
        tile_size: Maximum elements per cache tile (default
            `DEFAULT_SIMD_TILE_SIZE = 4096`).

    Returns:
        A `ParSpanStage[K]` ready for inline, `ComputeCtx`, or `Runtime`
        execution.
    """
    return ParSpanStage[K](kernel.copy(), tile_size=tile_size)
