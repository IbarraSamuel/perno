"""Fork-join parallel quicksort, `parallel_reduce`, and typed `oneshot_channel`.

Demonstrates:
- `with Runtime(RuntimeConfig(num_p_shards=4)) as rt:`
- `Runtime.compute` + zero-cost `DisjointSpan[Int]` + `join_recurse` (zero unsafe origin casts!)
- `Runtime.parallel_reduce` with defaulted `min_chunk`
- `oneshot_channel[SendInt]()` + `IoGroup.spawn(io, tx^, ...)` moving `OneshotSender`
"""

from std.testing import assert_equal, assert_true

from perno import (
    Duration,
    FiberIo,
    IoGroup,
    Runtime,
    RuntimeConfig,
    oneshot_channel,
)
from perno.spi import (
    ComputeCtx,
    DisjointSpan,
    OneshotSender,
    SendInt,
    join_recurse,
)


def _parallel_qsort(mut ctx: ComputeCtx, span: DisjointSpan[Int]) -> NoneType:
    var n = len(span)
    if n <= 32:
        for i in range(1, n):
            var key = span[i]
            var j = i - 1
            while j >= 0 and span[j] > key:
                span[j + 1] = span[j]
                j -= 1
            span[j + 1] = key
        return NoneType()

    var pivot = span[n // 2]
    var i = 0
    var j = n - 1
    while i <= j:
        while span[i] < pivot:
            i += 1
        while span[j] > pivot:
            j -= 1
        if i <= j:
            var tmp = span[i]
            span[i] = span[j]
            span[j] = tmp
            i += 1
            j -= 1

    var halves = span.split_disjoint(j + 1, i)
    _ = join_recurse(ctx, _parallel_qsort, halves[0], halves[1])
    return NoneType()


def main() raises:
    comptime N = 16_384
    var data = List[Int](capacity=N)
    var expected_sum: Int64 = 0
    for k in range(N):
        var v = ((k * 1103515245 + 12345) >> 4) & 0xFFFF
        data.append(v)
        expected_sum += Int64(v)

    var parallel_sum: Int64
    var delivered: Int

    with Runtime(RuntimeConfig(num_p_shards=4)) as rt:
        # 1. Parallel quicksort using `DisjointSpan` + `join_recurse`
        var span = DisjointSpan(Span(data))

        def _sort_task(mut ctx: ComputeCtx) {imm span} -> NoneType:
            return _parallel_qsort(ctx, span)

        _ = rt[].compute(_sort_task)

        # 2. Parallel checksum with `Runtime.parallel_reduce` (default `min_chunk`)
        def _sum_chunk(lo: Int, hi: Int) {imm span} -> Int64:
            var acc: Int64 = 0
            for idx in range(lo, hi):
                acc += Int64(span[idx])
            return acc

        def _combine(a: Int64, b: Int64) -> Int64:
            return a + b

        parallel_sum = rt[].parallel_reduce(
            0, N, Int64(0), _sum_chunk, _combine
        )

        # 3. Async `oneshot_channel[SendInt]()` with moved `OneshotSender`
        var sum_val = Int(parallel_sum)

        def _channel_demo(mut io: FiberIo[]) raises {imm sum_val} -> Int:
            var tx, rx = oneshot_channel[SendInt]()
            var grp = IoGroup.for_io(io)

            def _producer(
                mut pio: FiberIo[], var sender: OneshotSender[SendInt]
            ) raises {imm sum_val}:
                pio.sleep(Duration.ms(1))
                sender^.send(SendInt(sum_val))

            grp.spawn(io, tx^, _producer)
            var got = io.async_op(rx^)
            grp^.wait_all_raising(io)
            return got.value

        delivered = rt[].run_fiber(_channel_demo)

    for i in range(1, N):
        assert_true(data[i] >= data[i - 1], "array must be sorted")
    assert_equal(parallel_sum, expected_sum)
    assert_equal(delivered, Int(expected_sum))
    print(
        "parallel_quicksort OK: n=",
        N,
        "checksum=",
        parallel_sum,
        "oneshot=",
        delivered,
    )
