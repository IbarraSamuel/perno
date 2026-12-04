"""CI-verified Quickstart tests matching `README.md` snippets verbatim (`BL-29` / `UX-01`)."""

from std.testing import TestSuite, assert_equal, assert_true

from perno import (
    BufLease,
    BufLeaseScope,
    CalibratedClock,
    ClosingListener,
    ClosingStream,
    ComputeCtx,
    CoreMpscChannel,
    CoreShard,
    CoreSpscChannel,
    DefaultProactor,
    FiberExecutor,
    FiberIo,
    IoError,
    IoGroup,
    Just,
    OneshotChannel,
    ProactorConfig,
    RecvBufferedTimeoutSender,
    RecvTimeoutSender,
    RingProfile,
    Runtime,
    RuntimeConfig,
    ScopedInFlightOp,
    ScopedIoLease,
    Send,
    SimProactor,
    SlabAllocator,
    SleepSender,
    SockAddr,
    TcpListener,
    TcpStream,
    Then,
    TimingWheel,
    run_fiber,
)
from perno.core import (
    BufLeaseScope as CoreBufLeaseScope,
    RecvBufferedTimeoutSender as CoreRecvBufferedTimeoutSender,
    RecvTimeoutSender as CoreRecvTimeoutSender,
    ScopedInFlightOp as CoreScopedInFlightOp,
    SleepSender as CoreSleepSender,
)
from perno.fiber import run_fiber as fiber_run_fiber
from perno.io import (
    ClosingListener as IoClosingListener,
    ClosingStream as IoClosingStream,
    ScopedIoLease as IoScopedIoLease,
)
from perno.mem import (
    CalibratedClock as MemClock,
    SlabAllocator as MemSlab,
    TimingWheel as MemWheel,
)
from perno.proactor import DefaultProactor as ProactorDefault
from perno.sched import (
    ComputeCtx as SchedComputeCtx,
    Runtime as SchedRuntime,
    join_pure,
    parallel_reduce,
)
from perno.sync import (
    CoreMpscChannel as SyncCoreMpsc,
    CoreSpscChannel as SyncCoreSpsc,
    OneshotChannel as SyncOneshot,
    RigtorpSpsc,
    VyukovMpscQueue,
    oneshot_channel,
)


@fieldwise_init
struct _SendMsg(ImplicitlyCopyable, Send):
    var val: Int


def _readme_quickstart_compute() raises -> Tuple[Int, Int]:
    """Exact README Quickstart 1: Parallel Compute (`Runtime.compute` + `parallel_reduce`).
    """
    var cfg = RuntimeConfig()
    cfg.num_p_shards = 2
    var rt = Runtime[DefaultProactor](cfg)
    rt.start()

    def _sum_chunk(lo: Int, hi: Int) -> Int:
        var acc = 0
        for i in range(lo, hi):
            acc += i
        return acc

    def _add(a: Int, b: Int) -> Int:
        return a + b

    var total = rt.parallel_reduce(0, 10_000, 1024, 0, _sum_chunk, _add)

    def _fork_join(mut ctx: ComputeCtx) {imm total} -> Int:
        def _left(mut c: ComputeCtx) {imm total} -> Int:
            return total // 2

        def _right(mut c: ComputeCtx) {imm total} -> Int:
            return total - total // 2

        var pair = ctx.join_pure(_left, _right)
        return pair[0] + pair[1]

    var checked = rt.compute(_fork_join)
    rt.shutdown()
    return (total, checked)


def _readme_quickstart_tcp_echo() raises -> Int:
    """Exact README Quickstart 2: Async TCP Echo (`FiberExecutor.run_fiber` + `ClosingListener`/`ClosingStream`).
    """
    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _echo_demo(mut io: FiberIo[DefaultProactor]) raises -> Int:
        with TcpListener.bind(io, SockAddr.loopback(0)).closing(io) as listener:
            var addr = listener[].local_addr()
            var grp = IoGroup[FiberIo[DefaultProactor]]()
            var echoed = 0

            def _server(
                mut sio: FiberIo[DefaultProactor],
            ) raises {var listener, mut echoed}:
                with listener[].accept(sio).closing(sio) as conn:
                    var rstream = conn[].recv_stream(sio)
                    while case .some(var chunk) = rstream.next_scoped(sio):
                        with chunk^ as data:
                            echoed += conn[].send_all(sio, data)
                    rstream^.cancel_and_drain(sio)

            grp.spawn(io, _server)

            with TcpStream.connect(io, addr).closing(io) as client:
                var msg: List[UInt8] = [
                    UInt8(ord("p")),
                    UInt8(ord("e")),
                    UInt8(ord("r")),
                    UInt8(ord("n")),
                    UInt8(ord("o")),
                ]
                _ = client[].send_all(io, Span(msg))
                var reply: List[UInt8] = [0, 0, 0, 0, 0]
                client[].recv_exact(io, Span(reply))
                for i in range(len(msg)):
                    assert_equal(reply[i], msg[i])

            grp^.wait_all_raising(io)
            return echoed

    return exec.run_fiber(_echo_demo)


def _inc(var x: Int) -> Int:
    return x + 1


def test_readme_quickstart_compute() raises:
    var pair = _readme_quickstart_compute()
    var expected = (10_000 * 9_999) // 2
    assert_equal(pair[0], expected)
    assert_equal(pair[1], expected)


def test_readme_quickstart_tcp_echo() raises:
    var echoed = _readme_quickstart_tcp_echo()
    assert_equal(echoed, 5)


def test_readme_quickstart_layer0_and_sim() raises:
    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var v = shard.block_on(Then(Just[Int](41), _inc))
    assert_equal(v, 42)
    shard.block_on(SleepSender(UInt64(1_000)))

    # Free-function `run_fiber(shard, ...)` on deterministic `SimProactor`.
    var sim_shard = CoreShard[SimProactor](shard_id=UInt16(1))

    def _sim_app(mut io: FiberIo[SimProactor]) raises -> Int:
        io.io_sleep_ns(UInt64(1_000_000))
        return 7

    var sim_res = run_fiber(sim_shard, _sim_app)
    assert_equal(sim_res, 7)
    assert_true(sim_shard.proactor_ref().verify_zero_leaks())


def test_public_subpackage_exports() raises:
    var cfg = ProactorConfig()
    assert_equal(cfg.profile, RingProfile.LOW_LATENCY)

    var clock = MemClock()
    assert_true(clock.now_ns() > UInt64(0))
    var wheel = MemWheel()
    assert_equal(wheel.active_count(), 0)
    var slab = MemSlab(UInt16(0))
    _ = slab^

    var spsc = SyncCoreSpsc[_SendMsg, 8]()
    assert_true(spsc.try_send(_SendMsg(99)))
    var got = spsc.try_recv()
    assert_true(Bool(got))
    assert_equal(got.or_else(_SendMsg(0)).val, 99)

    var tx, rx = oneshot_channel[_SendMsg]()
    tx^.send(_SendMsg(123))
    var ov = rx.try_recv()
    assert_true(Bool(ov))
    assert_equal(ov.or_else(_SendMsg(0)).val, 123)

    var shard = CoreShard[ProactorDefault](shard_id=UInt16(2))
    shard.block_on(CoreSleepSender(UInt64(1_000)))

    def _noop(mut io: FiberIo[ProactorDefault]) -> Int:
        return 11

    assert_equal(fiber_run_fiber(shard, _noop), 11)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
