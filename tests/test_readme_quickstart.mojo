"""CI-verified core + `perno_compute` quickstart workflows & public three-tier export tests (`BL-29` / `R3-UX-10`).

Note: `README.md`, `perno_compute/README.md`, `docs/*.md`, and `examples/*.mojo`
are also compiled directly by `tests/test_docs.mojo` (`pixi run test-docs`).
"""

from std.collections import MutSpan
from std.math import abs
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from perno import (
    ClosingFile,
    ClosingListener,
    ClosingStream,
    ClosingUdpSocket,
    Duration,
    FiberIo,
    IoError,
    IoGroup,
    OneshotChannel,
    Runtime,
    RuntimeConfig,
    SockAddr,
    StopSource,
    StopToken,
    TcpListener,
    TcpStream,
    run,
    sim_run,
)
from perno._compat import (
    PERNO_VERSION,
    TESTED_MOJO_MIN_VERSION,
    TESTED_MOJO_SNAPSHOT,
)
from perno.experimental import (
    FiberSnapshot as ExpFiberSnapshot,
    LinuxProactorKind as ExpLinuxProactorKind,
    UringTier as ExpUringTier,
)
from perno.spi import (
    BufLease,
    BufLeaseScope,
    CalibratedClock,
    ComputeCtx,
    CoreMpscChannel,
    CoreShard,
    CoreShard as SpiCoreShard,
    CoreSpscChannel,
    DEFAULT_SLAB_STATS,
    DefaultProactor,
    DisjointSpan,
    FiberExecutor,
    FileReadAtSender,
    FileSyncSender,
    FileWriteAtSender,
    IntrusiveOpHeader as SpiIntrusiveOpHeader,
    IoBufferDomain as SpiIoBufferDomain,
    Just,
    NoopProactor as SpiNoopProactor,
    OpKind,
    ProactorConfig,
    RecvBufferedTimeoutSender,
    RecvTimeoutSender,
    RingProfile,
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
    StatsSlabAllocator,
    StopCallbackNode,
    StopTokenProvider,
    Then,
    TickPollHook as SpiTickPollHook,
    TimingWheel,
    WithStopToken,
    group,
    join_recurse_raises,
    run_fiber,
    then,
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
from perno_compute.introspect import rt_run_traced, to_mermaid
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
from perno_compute.pipeline import (
    ComptSpread,
    F,
    fn_stage,
    group as pipe_group,
    named,
    spread,
    stage,
)
from perno.proactor import (
    DefaultProactor as ProactorDefault,
    SimFaultConfig as ProactorSimFaultConfig,
)
from perno.resilience import (
    RetryPolicy,
    fallback,
    hedged_race,
    retry,
    sleep_stoppable,
    timeout,
)
from perno.sched import (
    ComputeCtx as SchedComputeCtx,
    DisjointSpan as SchedDisjointSpan,
    Runtime as SchedRuntime,
    join_pure,
    join_recurse_raises as sched_join_recurse_raises,
    parallel_reduce,
)
from perno_compute.simd import (
    BiasSimd,
    CastSimd,
    ClampSimd,
    ScaleSimd,
    par_span,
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
    """Feature workflow: Parallel Compute (`with Runtime`, `parallel_reduce`, `compute`).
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
    """Feature workflow: Async TCP Echo (`FiberExecutor.run_fiber` + `ClosingListener`/`ClosingStream`).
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


def _inc(x: Int) -> Int:
    return x + 1


def _dbl(x: Int) -> Int:
    return x * 2


def _sq(x: Int) -> Int:
    return x * x


def _add10(x: Int) -> Int:
    return x + 10


def _sum3(a: Int, b: Int, c: Int) -> Int:
    return a + b + c


def _pack(v: Tuple[Tuple[Int, Int], Int]) -> Int:
    return v[0][0] * 100 + v[0][1] * 10 + v[1]


def _add1(var x: Int) -> Int:
    return x + 1


def _combine(var v: Tuple[Int, Int, Tuple[Int, Int]]) -> Int:
    return v[0] + v[1] + v[2][0] * v[2][1]


def _readme_quickstart_pipeline_introspect_tracing() raises -> (
    Tuple[Int, Int, Int, Int, String, String]
):
    """Feature workflow: Compute DAG Pipelines, `comptime_run`, Mermaid & Zero-Cost Tracing (`perno_compute`).
    """
    comptime ct_dag = (
        F[_inc] | (F[_dbl] & F[_sq] & F[_add10]) | ComptSpread[_sum3]
    )
    comptime CT_VAL = ct_dag.comptime_run[4]
    comptime assert CT_VAL == 50

    var scale = 3

    def _mul_scale(x: Int) {imm scale} -> Int:
        return x * scale

    var s_a = named["double"](fn_stage(_dbl))
    var s_b = named["square"](fn_stage(_sq))
    var s_c = named["scale"](stage[Int, Int](_mul_scale))
    var dag = (
        named["ingest"](fn_stage(_inc))
        | (s_a & s_b & s_c)
        | named["merge"](spread(_sum3))
    )
    var g_inner = s_a & s_b
    var grouped = (pipe_group(g_inner) & s_c) | fn_stage(_pack)

    var mermaid = to_mermaid(dag)

    var res: Int
    var grp_res: Int
    var span_count: Int
    var trace_text: String
    with Runtime(RuntimeConfig(num_p_shards=2)) as rt:
        res = dag.run(rt[], 4)
        grp_res = grouped.run(rt[], 4)
        var traced = rt_run_traced(rt[], dag, 4)
        assert_equal(traced[0], 50)
        span_count = traced[1].span_count()
        trace_text = traced[1].format_trace()

    return (CT_VAL, res, grp_res, span_count, mermaid, trace_text)


def _readme_quickstart_simd() raises -> Tuple[Float64, Float64, Float64]:
    """Feature workflow: Register-Fused SIMD Compute (`perno_compute.simd` + `par_span`).
    """
    comptime N = 16_385
    var inp = List[Float32](capacity=N)
    var out = List[Float64](length=N, fill=0.0)
    for i in range(N):
        inp.append(Float32(i % 20) - 5.0)

    var simd_stage = par_span(
        ScaleSimd[DType.float32](2.5)
        | BiasSimd[DType.float32](-3.0)
        | ClampSimd[DType.float32](-5.0, 20.0)
        | CastSimd[DType.float32, DType.float64]()
    )

    with Runtime(RuntimeConfig(num_p_shards=4)) as rt:
        simd_stage.run_spans(rt[], Span(inp), MutSpan(out))

    for i in range(N):
        var y = inp[i] * Float32(2.5) + Float32(-3.0)
        if y < Float32(-5.0):
            y = Float32(-5.0)
        elif y > Float32(20.0):
            y = Float32(20.0)
        assert_true(abs(out[i] - Float64(y)) < 1e-5)

    return (out[0], out[10], out[19])


def _readme_quickstart_resilience_dst() raises -> Tuple[Int, Int, Int, UInt64]:
    """Feature workflow: Zero-TLS Resilience & Deterministic Simulation Testing (`SimProactor`).
    """
    var shard = CoreShard[SimProactor](config=ProactorConfig(seed=UInt64(42)))
    var exec = FiberExecutor(shard)

    def _scenario(mut io: FiberIo[SimProactor]) raises -> Tuple[Int, Int, Int]:
        def _flaky(
            mut sio: FiberIo[SimProactor], attempt: Int, tok: StopToken
        ) raises IoError -> Int:
            if attempt < 2:
                raise IoError.CONNREFUSED
            return 100 + attempt

        var r_val = retry(
            io,
            RetryPolicy.exponential(
                max_attempts=4,
                initial_backoff=Duration.ms(10),
                max_backoff=Duration.ms(50),
            ),
            _flaky,
        )

        def _slow_call(
            mut sio: FiberIo[SimProactor], tok: StopToken
        ) raises IoError -> Int:
            def _hang(
                mut iio: FiberIo[SimProactor], itok: StopToken
            ) raises IoError -> Int:
                sleep_stoppable(iio, Duration.secs(30), itok)
                return 1

            return timeout(sio, Duration.ms(20), _hang, tok)

        def _cached(
            mut sio: FiberIo[SimProactor], tok: StopToken
        ) raises IoError -> Int:
            return 777

        var fb_val = fallback(io, _slow_call, _cached)

        def _primary(
            mut sio: FiberIo[SimProactor], tok: StopToken
        ) raises IoError -> Int:
            sleep_stoppable(sio, Duration.secs(30), tok)
            return 1

        def _backup(
            mut sio: FiberIo[SimProactor], tok: StopToken
        ) raises IoError -> Int:
            sleep_stoppable(sio, Duration.ms(5), tok)
            return 888

        var hr_val = hedged_race(io, _primary, _backup, Duration.ms(15))
        return (r_val, fb_val, hr_val)

    var out = exec.run_fiber(_scenario)
    var virtual_ms = shard.proactor_ref().virtual_now_ns // UInt64(1_000_000)
    assert_true(shard.proactor_ref().verify_zero_leaks())
    return (out[0], out[1], out[2], virtual_ms)


def _readme_quickstart_layer0_algebra_and_slab() raises -> (
    Tuple[Int, Int, Int, Int]
):
    """Feature workflow: Layer-0 Zero-Alloc P2300 Algebra & Hybrid `StatsSlabAllocator`.
    """
    var shard = CoreShard()
    var sender = (Just(10) | then(_add1)) & Just(20) & group(
        Just(3) & Just(4)
    ) | then(_combine)
    var result = shard.block_on(sender^)

    var fast = SlabAllocator()
    var tracked = StatsSlabAllocator()

    guard case .some(fp) = fast.alloc[UInt64]() else:
        raise Error("fast alloc failed")
    guard case .some(tp) = tracked.alloc[UInt64]() else:
        raise Error("tracked alloc failed")
    fast.free_typed(fp)
    tracked.free_typed(tp)

    return (
        result,
        fast.local_allocs(),
        tracked.local_allocs(),
        tracked.local_frees(),
    )


def test_readme_quickstart_compute() raises:
    var pair = _readme_quickstart_compute()
    var expected = (10_000 * 9_999) // 2
    assert_equal(pair[0], expected)
    assert_equal(pair[1], expected)


def test_readme_quickstart_tcp_echo() raises:
    var echoed = _readme_quickstart_tcp_echo()
    assert_equal(echoed, 5)


def test_readme_quickstart_pipeline_introspect_tracing() raises:
    var out = _readme_quickstart_pipeline_introspect_tracing()
    assert_equal(out[0], 50)
    assert_equal(out[1], 50)
    assert_equal(out[2], 972)
    assert_equal(out[3], 5)
    assert_true("flowchart LR" in out[4])
    assert_true("ingest" in out[4])
    assert_true("merge" in out[4])
    assert_true("ingest" in out[5])
    assert_true("merge" in out[5])


def test_readme_quickstart_simd() raises:
    var out = _readme_quickstart_simd()
    assert_true(abs(out[0] - Float64(-5.0)) < 1e-5)
    assert_true(abs(out[1] - Float64(9.5)) < 1e-5)
    assert_true(abs(out[2] - Float64(20.0)) < 1e-5)


def test_readme_quickstart_resilience_dst() raises:
    var out = _readme_quickstart_resilience_dst()
    assert_equal(out[0], 102)
    assert_equal(out[1], 777)
    assert_equal(out[2], 888)
    assert_true(out[3] >= UInt64(60) and out[3] < UInt64(1000))


def test_readme_quickstart_layer0_algebra_and_slab() raises:
    var out = _readme_quickstart_layer0_algebra_and_slab()
    assert_equal(out[0], 43)
    comptime if DEFAULT_SLAB_STATS:
        assert_equal(out[1], 1)
    else:
        assert_equal(out[1], 0)
    assert_equal(out[2], 1)
    assert_equal(out[3], 1)


def test_readme_quickstart_layer0_and_sim() raises:
    var shard = CoreShard()
    var v = shard.block_on(Then(Just[Int](41), _add1))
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
    assert_false(stop_src.stop_requested())

    def _noop(mut io: FiberIo[ProactorDefault]) -> Int:
        return 11

    assert_equal(fiber_run_fiber(shard, _noop), 11)


def test_wave3_perno_run_and_sim_run() raises:
    """Verifies Gap 11.8 one-line `perno.run` & `perno.sim_run` + auto leak check.
    """

    def _live_entry(mut io: FiberIo[DefaultProactor]) raises -> Int:
        io.sleep(Duration.us(100))
        return 42

    assert_equal(run(_live_entry, config=RuntimeConfig(num_p_shards=1)), 42)

    def _sim_entry(mut io: FiberIo[SimProactor]) raises -> Int:
        io.sleep(Duration.ms(25))
        return 99

    var r1 = sim_run(_sim_entry, seed=UInt64(1337))
    assert_equal(r1.value, 99)
    assert_equal(r1.seed, UInt64(1337))
    assert_true(r1.virtual_now_ns >= Duration.ms(25).as_ns())
    assert_equal(r1.open_fds, 0)
    assert_true(r1.zero_leaks)

    var r2 = sim_run(UInt64(2026), SimFaultConfig(), _sim_entry)
    assert_equal(r2^.into_value(), 99)


def test_wave3_three_tier_api_and_compat_exports() raises:
    """Verifies Gap 13.8 `perno.spi`, `perno.experimental`, and `perno._compat` exports.
    """
    assert_equal(String(PERNO_VERSION), "0.2.0")
    assert_true(TESTED_MOJO_MIN_VERSION.byte_length() > 0)
    assert_true(TESTED_MOJO_SNAPSHOT.byte_length() > 0)
    assert_equal(SpiIoBufferDomain.GPU_PINNED.raw_value(), UInt8(3))
    var hook = SpiTickPollHook()
    assert_false(hook.is_active())
    var noop_shard = SpiCoreShard[SpiNoopProactor](shard_id=UInt16(0))
    _ = noop_shard
    assert_equal(ExpUringTier.TIER0_6_12, ExpUringTier.TIER0_6_12)
    assert_equal(ExpLinuxProactorKind.IO_URING, ExpLinuxProactorKind.IO_URING)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
