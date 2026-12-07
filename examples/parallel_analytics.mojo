"""Parallel data analytics and batched lock-free SPSC streaming.

Demonstrates:
- `Runtime.parallel_for_chunks` + `DisjointSpan[Float64]` for zero-unsafe-cast parallel transforms
- `Runtime.parallel_reduce` computing `(sum, min, max)` statistics in a single parallel pass
- `Runtime.compute` + frameless `ComputeCtx.join_pure` recursive divide-and-conquer dot product
- `CoreSpscChannel[SendInt, 256]` batched `try_send_batch` / `try_recv_batch` streaming
"""

from std.testing import assert_equal, assert_true

from perno import Runtime, RuntimeConfig
from perno.spi import (
    ComputeCtx,
    CoreSpscChannel,
    DisjointSpan,
    SendInt,
    join_recurse,
)


struct _Stats(ImplicitlyCopyable, Movable):
    var sum: Float64
    var min_val: Float64
    var max_val: Float64

    def __init__(out self, sum: Float64, min_val: Float64, max_val: Float64):
        self.sum = sum
        self.min_val = min_val
        self.max_val = max_val


struct _DotPair(ImplicitlyCopyable, Movable):
    var a: DisjointSpan[Float64]
    var b: DisjointSpan[Float64]

    def __init__(out self, a: DisjointSpan[Float64], b: DisjointSpan[Float64]):
        self.a = a
        self.b = b


def _dot_recursive(mut ctx: ComputeCtx, pair: _DotPair) -> Float64:
    var n = len(pair.a)
    if n <= 256:
        var acc: Float64 = 0.0
        for i in range(n):
            acc += pair.a[i] * pair.b[i]
        return acc
    var mid = n // 2
    var ah = pair.a.split_at(mid)
    var bh = pair.b.split_at(mid)
    var res = join_recurse(
        ctx,
        _dot_recursive,
        _DotPair(ah[0], bh[0]),
        _DotPair(ah[1], bh[1]),
    )
    return res[0] + res[1]


def _sq_norm_recurse(
    mut ctx: ComputeCtx, span: DisjointSpan[Float64]
) -> Float64:
    var n = len(span)
    if n <= 512:
        var acc: Float64 = 0.0
        for i in range(n):
            acc += span[i] * span[i]
        return acc
    var halves = span.split_at(n // 2)
    var pair = join_recurse(ctx, _sq_norm_recurse, halves[0], halves[1])
    return pair[0] + pair[1]


def main() raises:
    comptime N = 65_536
    var xs = List[Float64](capacity=N)
    var weights = List[Float64](capacity=N)
    for i in range(N):
        xs.append(Float64((i % 251) - 100))
        weights.append(Float64(1 + (i % 7)))

    var stats: _Stats
    var dot: Float64
    var sq_norm: Float64

    with Runtime(RuntimeConfig(num_p_shards=4)) as rt:
        var x_span = DisjointSpan(Span(xs))
        var w_span = DisjointSpan(Span(weights))

        # 1. Parallel in-place affine transform (`x[i] = x[i] * 2.0 + 3.0`) across chunks
        def _transform_chunk(lo: Int, hi: Int) {imm x_span}:
            for idx in range(lo, hi):
                x_span[idx] = x_span[idx] * 2.0 + 3.0

        rt[].parallel_for_chunks(0, N, 1024, _transform_chunk)

        # 2. Single-pass parallel `(sum, min, max)` reduction
        def _stats_chunk(lo: Int, hi: Int) {imm x_span} -> _Stats:
            var s: Float64 = 0.0
            var mn = x_span[lo]
            var mx = x_span[lo]
            for idx in range(lo, hi):
                var v = x_span[idx]
                s += v
                if v < mn:
                    mn = v
                if v > mx:
                    mx = v
            return _Stats(s, mn, mx)

        def _merge_stats(a: _Stats, b: _Stats) -> _Stats:
            var mn = a.min_val if a.min_val < b.min_val else b.min_val
            var mx = a.max_val if a.max_val > b.max_val else b.max_val
            return _Stats(a.sum + b.sum, mn, mx)

        stats = rt[].parallel_reduce(
            0, N, _Stats(0.0, 1e30, -1e30), _stats_chunk, _merge_stats
        )

        # 3. Run dot product and L2^2 norm concurrently via frameless `ctx.join_pure`,
        #    with each branch recursively parallelized via `join_recurse`.
        def _run_both(
            mut ctx: ComputeCtx,
        ) {imm x_span, imm w_span} -> Tuple[Float64, Float64]:
            def _do_dot(mut c: ComputeCtx) {imm x_span, imm w_span} -> Float64:
                return _dot_recursive(c, _DotPair(x_span, w_span))

            def _do_norm(mut c: ComputeCtx) {imm x_span} -> Float64:
                return _sq_norm_recurse(c, x_span)

            return ctx.join_pure(_do_dot, _do_norm)

        var pair_res = rt[].compute(_run_both)
        dot = pair_res[0]
        sq_norm = pair_res[1]

    # Verify exact parity against sequential reference
    var exp_sum: Float64 = 0.0
    var exp_min = xs[0]
    var exp_max = xs[0]
    var exp_dot: Float64 = 0.0
    var exp_sq: Float64 = 0.0
    for i in range(N):
        var v = xs[i]
        exp_sum += v
        if v < exp_min:
            exp_min = v
        if v > exp_max:
            exp_max = v
        exp_dot += v * weights[i]
        exp_sq += v * v

    assert_true(abs(stats.sum - exp_sum) < 1e-6)
    assert_equal(stats.min_val, exp_min)
    assert_equal(stats.max_val, exp_max)
    assert_true(abs(dot - exp_dot) < 1e-6)
    assert_true(abs(sq_norm - exp_sq) < 1e-3)

    # 4. High-throughput batched lock-free SPSC streaming (`B=64` batches)
    comptime TOTAL_RECS = 4096
    comptime BATCH = 64
    var ch = CoreSpscChannel[SendInt, 256]()
    var tx_batch = List[SendInt](length=BATCH, fill=SendInt(0))
    var rx_batch = List[SendInt](length=BATCH, fill=SendInt(0))

    var produced = 0
    var consumed = 0
    var checksum: Int64 = 0
    while consumed < TOTAL_RECS:
        var to_send = BATCH
        if produced + to_send > TOTAL_RECS:
            to_send = TOTAL_RECS - produced
        if to_send > 0:
            for k in range(to_send):
                tx_batch[k] = SendInt(produced + k)
            var pushed = ch.try_send_batch(Span(tx_batch)[0:to_send])
            produced += pushed

        var got = ch.try_recv_batch(Span(rx_batch))
        for k in range(got):
            assert_equal(rx_batch[k].value, consumed + k)
            checksum += Int64(rx_batch[k].value)
        consumed += got

    var expected_chk = Int64(TOTAL_RECS) * Int64(TOTAL_RECS - 1) // 2
    assert_equal(checksum, expected_chk)
    print(
        "parallel_analytics OK: n=",
        N,
        "min=",
        stats.min_val,
        "max=",
        stats.max_val,
        "dot=",
        dot,
        "spsc_checksum=",
        checksum,
    )
