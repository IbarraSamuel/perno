"""Structured concurrency: scatter-gather fan-out, hedged race (`io_select`), and Layer-0 P2300.

Demonstrates:
- Scatter-gather fan-out with `IoGroup.for_io(io)` + moved `OneshotSender[SendInt]` / `SendString`
- Hedged request race via `io_select(io, slow_primary, fast_replica)` canceling the losing timer
- Pure Layer-0 zero-allocation P2300 sender pipeline (`Just`, `Then`, `LetValue`, `WhenAll`, `WithTimeout`)
  executed directly on `CoreShard.block_on` with zero fibers
"""

from std.testing import assert_equal, assert_true

from perno import (
    Duration,
    FiberIo,
    IoGroup,
    oneshot_channel,
)
from perno.spi import (
    CalibratedClock,
    CoreShard,
    FiberExecutor,
    Just,
    LetValue,
    OneshotSender,
    SendInt,
    SendString,
    SleepSender,
    Then,
    WhenAll,
    WithTimeout,
    io_select,
)


def _tag_primary(var _done: NoneType) -> Int:
    return 101


def _tag_replica(var _done: NoneType) -> Int:
    return 202


def _double_val(var x: Int) -> Int:
    return x * 2


def _return_42(var _done: NoneType) -> Int:
    return 42


def _spawn_delayed_42(
    var _x: Int,
) -> Then[SleepSender, Int, type_of(_return_42)]:
    return Then(SleepSender(Duration.ms(1)), _return_42)


def _fanout_and_hedge(mut io: FiberIo[]) raises -> Tuple[Int, String, Int]:
    # 1. Scatter-gather fan-out: spawn 3 numeric microservices + 1 metadata service concurrently.
    var tx0, rx0 = oneshot_channel[SendInt]()
    var tx1, rx1 = oneshot_channel[SendInt]()
    var tx2, rx2 = oneshot_channel[SendInt]()
    var tx_tag, rx_tag = oneshot_channel[SendString]()

    var grp = IoGroup.for_io(io)

    def _svc_a(mut sio: FiberIo[], var tx: OneshotSender[SendInt]) raises:
        sio.sleep(Duration.ms(2))
        tx^.send(SendInt(10))

    def _svc_b(mut sio: FiberIo[], var tx: OneshotSender[SendInt]) raises:
        sio.sleep(Duration.ms(1))
        tx^.send(SendInt(20))

    def _svc_c(mut sio: FiberIo[], var tx: OneshotSender[SendInt]) raises:
        sio.yield_now()
        tx^.send(SendInt(30))

    def _svc_meta(mut sio: FiberIo[], var tx: OneshotSender[SendString]) raises:
        sio.sleep(Duration.ms(1))
        tx^.send(SendString("us-east-1"))

    grp.spawn(io, tx0^, _svc_a)
    grp.spawn(io, tx1^, _svc_b)
    grp.spawn(io, tx2^, _svc_c)
    grp.spawn(io, tx_tag^, _svc_meta)

    var total = (
        io.async_op(rx0^).value
        + io.async_op(rx1^).value
        + io.async_op(rx2^).value
    )
    var region = io.async_op(rx_tag^).value
    grp^.wait_all_raising(io)

    # 2. Hedged request race via `io_select`: fast replica (2 ms) beats slow primary (250 ms),
    #    and `IoSelect` automatically cancels and drains the slow primary timer.
    var slow_primary = Then(SleepSender(Duration.ms(250)), _tag_primary)
    var fast_replica = Then(SleepSender(Duration.ms(2)), _tag_replica)
    var winner = io_select(io, slow_primary^, fast_replica^)
    var winner_code = (
        winner^.take_first() if winner.is_first() else winner^.take_second()
    )
    return (total, region^, winner_code)


def _run_layer0_p2300_pipeline(mut shard: CoreShard[]) raises -> Int:
    # Pure Layer-0 stack-emplaced P2300 combinator graph (0 fibers, 0 heap allocs):
    #   branch1 = Just(21) | Then(x -> x * 2)              -> 42
    #   branch2 = Just(1)  | LetValue(_ -> Sleep(1ms)->42) -> 42
    #   graph   = WithTimeout(WhenAll(branch1, branch2), 500ms) -> (42, 42)
    var b1 = Then(Just(21), _double_val)
    var b2 = LetValue(Just(1), _spawn_delayed_42)
    var both = WhenAll(b1^, b2^)
    var bounded = WithTimeout(both^, Duration.ms(500))
    var pair = shard.block_on(bounded^)
    return pair[0] + pair[1]


def main() raises:
    var clock = CalibratedClock()
    var t0 = clock.now_ns()

    var shard = CoreShard()
    var exec = FiberExecutor(shard)
    var fanout = exec.run_fiber(_fanout_and_hedge)
    var p2300_sum = _run_layer0_p2300_pipeline(shard)

    var elapsed_ms = Float64(clock.now_ns() - t0) / 1_000_000.0
    assert_equal(fanout[0], 60)
    assert_equal(fanout[1], "us-east-1")
    assert_equal(fanout[2], 202)
    assert_equal(p2300_sum, 84)
    assert_true(
        elapsed_ms < 200.0,
        String(
            t"expected hedged race to cancel 250ms primary, took"
            t" {elapsed_ms} ms"
        ),
    )
    print(
        "async_fanout_race OK: fanout=",
        fanout[0],
        "region=",
        fanout[1],
        "hedge_winner=",
        fanout[2],
        "p2300_sum=",
        p2300_sum,
    )
