from std.atomic import Atomic, Ordering
from std.memory import MutOpaquePointer, MutPointer, OwnedPointer, Pointer
from std.testing import TestSuite, assert_equal, assert_false, assert_true
from std.time import sleep

from perno.core.duration import Duration
from perno.fiber.executor import FiberExecutor, FiberIo
from perno.proactor import DefaultProactor
from perno.proactor.sim import SimProactor
from perno.sched import (
    DiagnosticsHandlerFn,
    Runtime,
    RuntimeConfig,
    RuntimePhase,
)
from perno.sys.signal import SIGTERM, SIGUSR1, SignalSet, getpid, kill


struct _DiagCapture(Defaultable, not Movable):
    var count: Atomic[Int]
    var lock: Atomic[UInt8]
    var text: String

    def __init__(out self):
        self.count = Atomic[Int](0)
        self.lock = Atomic[UInt8](UInt8(0))
        self.text = String()


def _on_sigusr1_diag(
    ctx: MutOpaquePointer[MutUntrackedOrigin],
    dump: String,
):
    var cap = ctx.unsafe_bitcast[_DiagCapture]()
    while True:
        var expected = UInt8(0)
        if cap[].lock.compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.relaxed,
            weak=True,
        ](expected, UInt8(1)):
            break
    cap[].text = dump.copy()
    cap[].lock.store[ordering=Ordering.release](UInt8(0))
    _ = cap[].count.fetch_add[ordering=Ordering.release](1)


def _suspended_tagged_fiber(
    mut io: FiberIo[DefaultProactor],
    tag: StaticString,
    entered: MutPointer[Atomic[UInt8], MutUntrackedOrigin],
    release: MutPointer[Atomic[UInt8], MutUntrackedOrigin],
) raises:
    io.set_current_fiber_tag(tag)
    entered[].store[ordering=Ordering.release](UInt8(1))
    while release[].load[ordering=Ordering.acquire]() == UInt8(0):
        io.sleep(Duration.ms(5))


def test_runtime_dump_diagnostics_unstarted_and_live_fibers() raises:
    """Gap 12.7: `Runtime.dump_diagnostics()` works safely unstarted and started with live fibers.
    """
    # 1. Unstarted Runtime[SimProactor]
    var sim_rt = Runtime[SimProactor](
        RuntimeConfig(num_p_shards=2, enable_heartbeat=False)
    )
    var unstarted_buf = String()
    sim_rt.dump_diagnostics(unstarted_buf)
    assert_true("=== Perno Runtime Diagnostics ===" in unstarted_buf)
    assert_true("phase=STARTING" in unstarted_buf)
    assert_true("p_shards=2" in unstarted_buf)
    assert_true("[Shard 0]" in unstarted_buf)
    assert_true("[Shard 1]" in unstarted_buf)
    assert_true("last_progress_ns=" in unstarted_buf)
    assert_true("tick_budget_yields=" in unstarted_buf)
    _ = sim_rt^

    # 2. Started Runtime[DefaultProactor] with live suspended fibers on 2 shards
    with Runtime[DefaultProactor](
        RuntimeConfig(num_p_shards=2, enable_heartbeat=False)
    ) as rt:
        var ent0 = Atomic[UInt8](UInt8(0))
        var ent1 = Atomic[UInt8](UInt8(0))
        var rel = Atomic[UInt8](UInt8(0))
        var ent0_p = Pointer(to=ent0).unsafe_origin_cast[MutUntrackedOrigin]()
        var ent1_p = Pointer(to=ent1).unsafe_origin_cast[MutUntrackedOrigin]()
        var rel_p = Pointer(to=rel).unsafe_origin_cast[MutUntrackedOrigin]()

        def _f0(
            mut io: FiberIo[DefaultProactor],
        ) raises {imm ent0_p, imm rel_p}:
            _suspended_tagged_fiber(io, "diag-fiber-0", ent0_p, rel_p)

        def _f1(
            mut io: FiberIo[DefaultProactor],
        ) raises {imm ent1_p, imm rel_p}:
            _suspended_tagged_fiber(io, "diag-fiber-1", ent1_p, rel_p)

        var h0 = rt[].spawn_fiber_on_shard(0, _f0)
        var h1 = rt[].spawn_fiber_on_shard(1, _f1)

        var spins = 0
        while ent0.load[ordering=Ordering.acquire]() == UInt8(0) or ent1.load[
            ordering=Ordering.acquire
        ]() == UInt8(0):
            spins += 1
            if spins > 4000:
                raise Error("tagged diagnostic fibers did not start")
            sleep(0.0005)
        sleep(0.005)

        var live_buf = String()
        rt[].dump_diagnostics(live_buf)
        assert_true("=== Perno Runtime Diagnostics ===" in live_buf)
        assert_true("phase=READY" in live_buf)
        assert_true("p_shards=2" in live_buf)
        assert_true("[Shard 0]" in live_buf)
        assert_true("[Shard 1]" in live_buf)
        assert_true("Perno Live Fibers" in live_buf)
        assert_true("diag-fiber-0" in live_buf)
        assert_true("diag-fiber-1" in live_buf)
        assert_true("SUSPENDED" in live_buf)

        rel.store[ordering=Ordering.release](UInt8(1))
        h0^.join()
        h1^.join()


def test_runtime_enable_sigusr1_diagnostics_without_shutdown() raises:
    """Gap 12.7: `enable_sigusr1_diagnostics()` dumps on `SIGUSR1` without stopping `Runtime` or breaking `SIGTERM`.
    """
    with Runtime[DefaultProactor](
        RuntimeConfig(num_p_shards=2, enable_heartbeat=False)
    ) as rt:
        var cap = OwnedPointer[_DiagCapture](
            init_with=lambda () -> _DiagCapture: _DiagCapture()
        )
        var cap_opaque = (
            Pointer(to=cap[])
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        rt[].enable_shutdown_signals(SignalSet.shutdown_default())
        rt[].enable_sigusr1_diagnostics(
            write_to_stderr=False,
            callback=Optional[DiagnosticsHandlerFn](_on_sigusr1_diag),
            callback_ctx=Optional(cap_opaque),
        )

        var ent = Atomic[UInt8](UInt8(0))
        var rel = Atomic[UInt8](UInt8(0))
        var ent_p = Pointer(to=ent).unsafe_origin_cast[MutUntrackedOrigin]()
        var rel_p = Pointer(to=rel).unsafe_origin_cast[MutUntrackedOrigin]()

        def _live_f(
            mut io: FiberIo[DefaultProactor],
        ) raises {imm ent_p, imm rel_p}:
            _suspended_tagged_fiber(io, "sigusr1-live-fiber", ent_p, rel_p)

        var h = rt[].spawn_fiber_on_shard(0, _live_f)
        try:
            while ent.load[ordering=Ordering.acquire]() == UInt8(0):
                sleep(0.0005)
            sleep(0.005)

            # Trigger SIGUSR1 twice: must emit diagnostics and leave Runtime READY!
            assert_equal(kill(getpid(), SIGUSR1), 0)
            var w1 = 0
            while rt[].diag_dump_count() < UInt64(1):
                w1 += 1
                if w1 > 4000:
                    raise Error("SIGUSR1 #1 did not trigger diagnostics")
                sleep(0.0005)

            assert_equal(kill(getpid(), SIGUSR1), 0)
            var w2 = 0
            while cap[].count.load[ordering=Ordering.acquire]() < 2:
                w2 += 1
                if w2 > 4000:
                    raise Error(
                        "SIGUSR1 #2 did not invoke diagnostics callback"
                    )
                sleep(0.0005)

            assert_equal(rt[].phase(), RuntimePhase.READY)
            assert_true(rt[].is_ready())
            assert_false(rt[].stop_requested())
            assert_equal(rt[].last_signal(), Int32(0))

            var last_dump = rt[].last_sigusr1_diagnostics()
            assert_true("phase=READY" in last_dump)
            assert_true("sigusr1-live-fiber" in last_dump)
            while True:
                var exp = UInt8(0)
                if cap[].lock.compare_exchange[
                    success_ordering=Ordering.acquire_release,
                    failure_ordering=Ordering.relaxed,
                    weak=True,
                ](exp, UInt8(1)):
                    break
            var cap_text = cap[].text.copy()
            cap[].lock.store[ordering=Ordering.release](UInt8(0))
            assert_true(
                "sigusr1-live-fiber" in cap_text,
                String(
                    t"cap_text len={cap_text.byte_length()}"
                    t" content=[{cap_text}]"
                ),
            )

            # Verify shutdown signals (SIGTERM) still work cleanly!
            assert_equal(kill(getpid(), SIGTERM), 0)
            var ws = 0
            while not rt[].stop_requested():
                ws += 1
                if ws > 4000:
                    raise Error(
                        "SIGTERM did not trigger shutdown after SIGUSR1"
                    )
                sleep(0.0005)
            assert_equal(rt[].last_signal(), Int32(SIGTERM))
            assert_equal(rt[].phase(), RuntimePhase.DRAINING)
        except e:
            rel.store[ordering=Ordering.release](UInt8(1))
            h^.join()
            raise e^

        rel.store[ordering=Ordering.release](UInt8(1))
        h^.join()
        _ = cap


def test_runtime_drain_timeout_dumps_wedged_fibers() raises:
    """Gap 12.9: `Runtime.drain()` emits wedged-fiber diagnostics on `drain_timeout` expiry before `shutdown()`.
    """
    # 1. Explicit diag_writer overload capturing wedged fiber diagnostics
    var rt = Runtime[DefaultProactor](
        RuntimeConfig(num_p_shards=2, enable_heartbeat=False)
    )
    rt.start()

    var entered = Atomic[UInt8](UInt8(0))
    var ent_p = Pointer(to=entered).unsafe_origin_cast[MutUntrackedOrigin]()

    def _wedged_fiber(mut io: FiberIo[DefaultProactor]) raises {imm ent_p}:
        io.set_current_fiber_tag("wedged-drain-fiber")
        ent_p[].store[ordering=Ordering.release](UInt8(1))
        io.sleep(Duration.secs(30))

    var h = rt.spawn_fiber_on_shard(0, _wedged_fiber)
    while entered.load[ordering=Ordering.acquire]() == UInt8(0):
        sleep(0.0005)
    sleep(0.005)

    var diag_buf = String()
    var outcome = rt.drain(Duration.zero(), Duration.ms(25), diag_buf)
    assert_false(outcome.graceful)
    assert_equal(rt.phase(), RuntimePhase.STOPPED)
    assert_false(rt.is_ready())
    assert_true(diag_buf.byte_length() > 0)
    assert_true("=== Perno Runtime Diagnostics ===" in diag_buf)
    assert_true("[Shard 0]" in diag_buf)
    assert_true("wedged-drain-fiber" in diag_buf)
    assert_true("SUSPENDED" in diag_buf)
    assert_true("SLEEP/TIMEOUT" in diag_buf)
    _ = h^
    _ = rt^

    # 2. Default 2-arg drain() overload (call-site compatibility) also tears down cleanly
    var rt2 = Runtime[DefaultProactor](
        RuntimeConfig(num_p_shards=1, enable_heartbeat=False)
    )
    rt2.start()
    var entered2 = Atomic[UInt8](UInt8(0))
    var ent2_p = Pointer(to=entered2).unsafe_origin_cast[MutUntrackedOrigin]()

    def _wedged_fiber2(mut io: FiberIo[DefaultProactor]) raises {imm ent2_p}:
        io.set_current_fiber_tag("wedged-stderr-fiber")
        ent2_p[].store[ordering=Ordering.release](UInt8(1))
        io.sleep(Duration.secs(30))

    var h2 = rt2.spawn_fiber_on_shard(0, _wedged_fiber2)
    while entered2.load[ordering=Ordering.acquire]() == UInt8(0):
        sleep(0.0005)
    sleep(0.005)

    var outcome2 = rt2.drain(Duration.zero(), Duration.ms(15))
    assert_false(outcome2.graceful)
    assert_equal(rt2.phase(), RuntimePhase.STOPPED)
    _ = h2^
    _ = rt2^


def test_runtime_sigusr1_unstarted_start_reconfigure_and_shutdown() raises:
    """Signal watcher stays race-free across unstarted SIGUSR1, `start()`, reconfigure, and `shutdown()`.
    """
    var rt = Runtime[DefaultProactor](
        RuntimeConfig(num_p_shards=2, enable_heartbeat=False)
    )
    rt.enable_sigusr1_diagnostics(write_to_stderr=False)

    def _quick_unstarted(mut io: FiberIo[DefaultProactor]) raises -> Int:
        io.yield_now()
        return 7

    assert_equal(kill(getpid(), SIGUSR1), 0)
    assert_equal(rt.run_fiber(_quick_unstarted), 7)
    var spins = 0
    while rt.diag_dump_count() < UInt64(1):
        spins += 1
        if spins > 4000:
            raise Error("unstarted SIGUSR1 did not complete")
        sleep(0.0005)
    var unstarted_diag = rt.last_sigusr1_diagnostics()
    assert_true("fiber walk skipped" in unstarted_diag)

    rt.start()
    rt.enable_shutdown_signals(SignalSet.shutdown_default())
    assert_equal(kill(getpid(), SIGUSR1), 0)
    var spins2 = 0
    while rt.diag_dump_count() < UInt64(2):
        spins2 += 1
        if spins2 > 4000:
            raise Error("started SIGUSR1 after start() did not complete")
        sleep(0.0005)
    var started_diag = rt.last_sigusr1_diagnostics()
    assert_true("phase=READY" in started_diag)
    assert_true("[Shard 0]" in started_diag)
    assert_false("fiber walk skipped" in started_diag)

    rt.disable_sigusr1_diagnostics()
    rt.shutdown()
    _ = rt^


def _p13_diag_abandoned_sleep(
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    _ = arg
    var io = io_opaque.unsafe_bitcast[FiberIo[SimProactor]]()
    try:
        io[].sleep(Duration.secs(10))
    except:
        pass


def test_p1_3_runtime_dump_diagnostics_abandoned_fiber_counters() raises:
    """P1-3: `Runtime.dump_diagnostics()` surfaces `abandoned_fibers` and
    `abandoned_quarantined` counters at runtime and per-shard granularity.
    """
    var rt = Runtime[SimProactor](
        RuntimeConfig(num_p_shards=1, enable_heartbeat=False)
    )
    assert_equal(rt.abandoned_fibers(), UInt64(0))
    assert_equal(rt.abandoned_fibers_quarantined(), UInt64(0))

    var before_diag = rt.dump_diagnostics_to_string()
    assert_true("abandoned_fibers=0" in before_diag)
    assert_true("abandoned_quarantined=0" in before_diag)

    # Abandon a fiber on shard 0's FiberExecutor and tear down the executor.
    var exec = FiberExecutor(rt.shard(0)[])
    var dummy = 0
    _ = exec.spawn_fiber(
        _p13_diag_abandoned_sleep,
        Pointer(to=dummy)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    _ = exec.run_one_tick()
    _ = exec^
    _ = dummy

    assert_equal(rt.abandoned_fibers(), UInt64(1))
    var after_diag = rt.dump_diagnostics_to_string()
    assert_true("abandoned_fibers=1" in after_diag)
    assert_true("abandoned_quarantined=0" in after_diag)
    _ = rt^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
