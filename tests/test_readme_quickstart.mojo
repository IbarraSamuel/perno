"""CI-verified Quickstart tests matching `README.md` snippets verbatim (`BL-29` / `R3-UX-10`)."""

from std.testing import TestSuite, assert_equal, assert_true

from perno import (
    BufLease,
    BufLeaseScope,
    CalibratedClock,
    ClosingFile,
    ClosingListener,
    ClosingStream,
    ClosingUdpSocket,
    ComputeCtx,
    CoreMpscChannel,
    CoreShard,
    CoreSpscChannel,
    DefaultProactor,
    DisjointSpan,
    Duration,
    FiberExecutor,
    FiberIo,
    FileReadAtSender,
    FileSyncSender,
    FileWriteAtSender,
    IoError,
    IoGroup,
    Just,
    OneshotChannel,
    OpKind,
    ProactorConfig,
    RecvBufferedTimeoutSender,
    RecvTimeoutSender,
    RingProfile,
    Runtime,
    RuntimeConfig,
    ScopedInFlightOp,
    ScopedIoLease,
    Send,
    SendBytes,
    SendInt,
    SendScalar,
    SendString,
    SimFaultConfig,
    SimProactor,
    SlabAllocator,
    SleepSender,
    SockAddr,
    StopCallbackNode,
    StopSource,
    StopToken,
    StopTokenProvider,
    TcpListener,
    TcpStream,
    Then,
    TimingWheel,
    WithStopToken,
    join_recurse_raises,
    run_fiber,
)
from perno.core import (
    BufLeaseScope as CoreBufLeaseScope,
    Duration as CoreDuration,
    OpKind as CoreOpKind,
    ScopedInFlightOp as CoreScopedInFlightOp,
    SendInt as CoreSendInt,
    SleepSender as CoreSleepSender,
    WithStopToken as CoreWithStopToken,
)
from perno.fiber import run_fiber as fiber_run_fiber
from perno.io import (
    ClosingFile as IoClosingFile,
    ClosingListener as IoClosingListener,
    ClosingStream as IoClosingStream,
    ClosingUdpSocket as IoClosingUdpSocket,
    FileReadAtSender as IoFileReadAtSender,
    FileSyncSender as IoFileSyncSender,
    FileWriteAtSender as IoFileWriteAtSender,
    RecvBufferedTimeoutSender as IoRecvBufferedTimeoutSender,
    RecvTimeoutSender as IoRecvTimeoutSender,
    ScopedIoLease as IoScopedIoLease,
)
from perno.mem import (
    CalibratedClock as MemClock,
    SlabAllocator as MemSlab,
    TimingWheel as MemWheel,
)
from perno.proactor import (
    DefaultProactor as ProactorDefault,
    SimFaultConfig as ProactorSimFaultConfig,
)
from perno.sched import (
    ComputeCtx as SchedComputeCtx,
    DisjointSpan as SchedDisjointSpan,
    Runtime as SchedRuntime,
    join_pure,
    join_recurse_raises as sched_join_recurse_raises,
    parallel_reduce,
)
from perno.sync import (
    CoreMpscChannel as SyncCoreMpsc,
    CoreSpscChannel as SyncCoreSpsc,
    OneshotChannel as SyncOneshot,
    RigtorpSpsc,
    SendBytes as SyncSendBytes,
    SendInt as SyncSendInt,
    SendScalar as SyncSendScalar,
    SendString as SyncSendString,
    VyukovMpscQueue,
    oneshot_channel,
)


def _readme_quickstart_compute() raises -> Tuple[Int, Int]:
    """Exact README Quickstart 1: Parallel Compute (`with Runtime`, `parallel_reduce`, `compute`).
    """
    var total: Int
    var checked: Int
    with Runtime(RuntimeConfig(num_p_shards=2)) as rt:

        def _sum_chunk(lo: Int, hi: Int) -> Int:
            var acc = 0
            for i in range(lo, hi):
                acc += i
            return acc

        def _add(a: Int, b: Int) -> Int:
            return a + b

        total = rt[].parallel_reduce(0, 10_000, 0, _sum_chunk, _add)

        def _fork_join(mut ctx: ComputeCtx) {imm total} -> Int:
            def _left(mut c: ComputeCtx) {imm total} -> Int:
                return total // 2

            def _right(mut c: ComputeCtx) {imm total} -> Int:
                return total - total // 2

            var pair = ctx.join_pure(_left, _right)
            return pair[0] + pair[1]

        checked = rt[].compute(_fork_join)
    return (total, checked)


def _readme_quickstart_tcp_echo() raises -> Int:
    """Exact README Quickstart 2: Async TCP Echo (`FiberExecutor.run_fiber` + `ClosingListener`/`ClosingStream`).
    """
    var shard = CoreShard()
    var exec = FiberExecutor(shard)

    def _echo_demo(mut io: FiberIo[]) raises -> Int:
        with TcpListener.bind(io, SockAddr.localhost(0)).closing(
            io
        ) as listener:
            var addr = listener[].local_addr()
            var grp = IoGroup.for_io(io)
            var echoed = 0

            def _server(
                mut sio: FiberIo[],
            ) raises {var listener, mut echoed}:
                with listener[].accept(sio).closing(sio) as conn:
                    var rstream = conn[].recv_stream()
                    while case .some(var chunk) = rstream.next_scoped(sio):
                        with chunk^ as data:
                            echoed += conn[].send_all(sio, data)

            grp.spawn(io, _server)

            with TcpStream.connect(io, addr).closing(io) as client:
                _ = client[].send_all(io, "perno")
                var reply = List[UInt8](length=5, fill=UInt8(0))
                client[].recv_exact(io, Span(reply))
                assert_equal(StringSpan(unsafe_from_utf8=Span(reply)), "perno")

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
    var shard = CoreShard()
    var v = shard.block_on(Then(Just[Int](41), _inc))
    assert_equal(v, 42)
    shard.block_on(SleepSender(Duration.us(1)))

    # Free-function `run_fiber(shard, ...)` on deterministic `SimProactor` virtual clock.
    var sim_shard = CoreShard[SimProactor](shard_id=UInt16(1))

    def _sim_app(mut io: FiberIo[SimProactor]) raises -> Int:
        io.sleep(Duration.secs(1))
        return 7

    var sim_res = run_fiber(sim_shard, _sim_app)
    assert_equal(sim_res, 7)
    assert_true(
        sim_shard.proactor_ref().virtual_now_ns >= Duration.secs(1).as_ns()
    )
    assert_true(sim_shard.proactor_ref().verify_zero_leaks())


def test_public_subpackage_exports() raises:
    var cfg = ProactorConfig(sim_faults=ProactorSimFaultConfig())
    assert_equal(cfg.profile, RingProfile.LOW_LATENCY)

    var clock = MemClock()
    assert_true(clock.now_ns() > UInt64(0))
    var wheel = MemWheel()
    assert_equal(wheel.active_count(), 0)
    var slab = MemSlab(UInt16(0))
    _ = slab^

    var spsc = SyncCoreSpsc[SyncSendInt, 8]()
    assert_true(spsc.try_send(SyncSendInt(99)))
    var got = spsc.try_recv()
    assert_true(Bool(got))
    assert_equal(got.or_else(SyncSendInt(0)).value, 99)

    var tx, rx = oneshot_channel[SendInt]()
    tx^.send(SendInt(123))
    var ov = rx.try_recv()
    assert_true(Bool(ov))
    assert_equal(ov.or_else(SendInt(0)).value, 123)

    var sc = SyncSendScalar[DType.float64](3.5)
    assert_equal(sc.value, Float64(3.5))
    var ss = SyncSendString("hi")
    assert_equal(ss.value, "hi")
    var sb = SyncSendBytes(List[UInt8](length=2, fill=UInt8(1)))
    assert_equal(len(sb), 2)

    var arr = [4, 2, 1, 3]
    var ds = SchedDisjointSpan(Span(arr))
    assert_equal(len(ds.split_at(2)[0]), 2)
    assert_equal(CoreOpKind.RECV, OpKind.RECV)

    var shard = CoreShard[ProactorDefault](shard_id=UInt16(2))
    var stop_src = StopSource()
    shard.block_on(
        CoreWithStopToken(CoreSleepSender(CoreDuration.us(1)), stop_src.token())
    )

    def _noop(mut io: FiberIo[ProactorDefault]) -> Int:
        return 11

    assert_equal(fiber_run_fiber(shard, _noop), 11)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
