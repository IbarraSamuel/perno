"""Gate 2 Empirical Challenger Shard 1 Regression & Stress Suite.

Covers:
  - Regression for Runtime signal-watcher lifecycle UAF/race (`_stop_signal_watcher_thread`
    destroying `_sig_args` / `_sig_watcher` before `pthread_join` during `enable_sigusr1_diagnostics`
    reconfiguration and `SIGUSR1` + `drain()` / `shutdown()` bursts).
  - Multi-shard `AsyncRwLock` contention, writer fairness under continuous readers,
    and cancel-while-waiting (`WithStopToken` / `WithTimeout`) unblocking (`Gap 3.1`).
  - `Broadcast` slow-subscriber ring wraparound, lag recovery, close draining,
    send-after-close, and `alloc_spy == 0` (`Gap 3.1`).
  - `IoGroup.spawn` steady-state `alloc_spy == 0` across all 6 overloads + mixed
    oversized (> 4096 B) captures (`Gap 3.2`) and 1,000+ sequential `Runtime.run_fiber`
    `StackPool` reuse (`Gap 1.5`).
  - `TaskPriority.{LATENCY, BACKGROUND}` routing (`Gap 10.7`), wedged-fiber `drain()`
    diagnostics (`Gap 12.9`), and `SimShardWorld` cross-shard SPSC/MPSC latency
    determinism across seeds (`Gap 12.1`).
"""

from std.atomic import Atomic, Ordering
from std.collections import Array, List
from std.ffi import OwnedDLHandle
from std.memory import MutOpaquePointer, MutPointer, Pointer
from std.os import abort, getenv
from std.testing import TestSuite, assert_equal, assert_false, assert_true
from std.time import sleep

from perno import (
    AsyncRwLock,
    Broadcast,
    Duration,
    FiberIo,
    IoGroup,
    Runtime,
    RuntimeConfig,
    StopSource,
    TaskPriority,
)
from perno.core.combinators import with_timeout
from perno.core.error import IoError
from perno.core.header import IntrusiveOpHeader, OpKind, WorkerHandle
from perno.core.traits import SendString
from perno.core.waker import ShardWaker
from perno.fiber.executor import FiberExecutor
from perno.fiber.stack_pool import StackPool, guard_registry_chunk_count
from perno.io.traits import Io, ProactorIo
from perno.proactor.traits import (
    FAULT_SCHED_SHUFFLE,
    FAULT_TAIL_SPIKE,
    ProactorConfig,
    SimFaultConfig,
)
from perno.sched import SimShardWorld, SimShardWorldConfig
from perno.sched.heartbeat import ComputeCtx
from perno.spi import CoreShard, DefaultProactor, SimProactor
from perno.sys.signal import SIGUSR1, SignalSet, getpid, kill
from tests.support.alloc_spy_guard import assert_alloc_spy_required


struct _ChallengerSpy(Deinitable, not Movable):
    var active: Bool
    var _thread_spy: Bool
    var _dl: Optional[OwnedDLHandle]

    def __init__(out self, prefer_thread_spy: Bool = False) raises:
        var req = getenv("PERNO_REQUIRE_ALLOC_SPY", "") == "1"
        var pre = (
            getenv("DYLD_INSERT_LIBRARIES", "") != ""
            or getenv("LD_PRELOAD", "") != ""
        )
        if not req and not pre:
            self.active = False
            self._thread_spy = False
            self._dl = None
            return
        var dl = OwnedDLHandle()
        var thread_spy = (
            prefer_thread_spy
            and dl.check_symbol("perno_alloc_spy_thread_count")
            and dl.check_symbol("perno_alloc_spy_thread_reset")
        )
        var ok = thread_spy or (
            dl.check_symbol("perno_alloc_spy_count")
            and dl.check_symbol("perno_alloc_spy_reset")
        )
        assert_alloc_spy_required(ok)
        self.active = ok
        self._thread_spy = thread_spy
        self._dl = Optional(dl^)

    def reset(self) raises:
        if self.active:
            var f = (
                self._dl.value()
                .get_function[NoneType](
                    "perno_alloc_spy_thread_reset"
                ) if self._thread_spy else self._dl.value()
                .get_function[NoneType]("perno_alloc_spy_reset")
            )
            f()

    def count(self) raises -> UInt64:
        if not self.active:
            return UInt64(0)
        var f = (
            self._dl.value()
            .get_function[UInt64](
                "perno_alloc_spy_thread_count"
            ) if self._thread_spy else self._dl.value()
            .get_function[UInt64]("perno_alloc_spy_count")
        )
        return f()


def _burst_fiber(mut io: FiberIo[DefaultProactor]) raises:
    io.set_current_fiber_tag("challenger-burst-fiber")
    io.sleep(Duration.ms(2))


def test_runtime_signal_watcher_reconfigure_and_sigusr1_drain_no_uaf() raises:
    """Regression: `_stop_signal_watcher_thread` must join the signal watcher
    thread BEFORE freeing `_sig_args` or closing `_sig_watcher`."""
    for iteration in range(6):
        var rt = Runtime[DefaultProactor](
            RuntimeConfig(num_p_shards=2, enable_heartbeat=True)
        )
        rt.start()
        # Reconfigure signal watcher from shutdown-only to shutdown + SIGUSR1
        # (triggers `_sync_signal_watcher` -> `_stop_signal_watcher_thread`).
        rt.enable_shutdown_signals(SignalSet.shutdown_default())
        rt.enable_sigusr1_diagnostics(write_to_stderr=False)

        var handles = List[type_of(rt.spawn_fiber_on_shard(0, _burst_fiber))]()
        for k in range(6):
            handles.append(rt.spawn_fiber_on_shard(k & 1, _burst_fiber))
            if (k & 1) == 0:
                _ = kill(getpid(), SIGUSR1)

        _ = kill(getpid(), SIGUSR1)
        if (iteration & 1) == 0:
            var buf = String()
            _ = rt.drain(Duration.zero(), Duration.ms(20), buf)
        else:
            rt.shutdown()
        _ = handles^
        _ = rt^


def test_runtime_wedged_fibers_drain_diagnostics() raises:
    """Gap 12.9: Multiple wedged fibers across shards (sleep + RwLock + Broadcast)
    are all reported on `drain()` timeout expiry before clean shutdown."""
    var rt = Runtime[DefaultProactor](
        RuntimeConfig(num_p_shards=2, enable_heartbeat=False)
    )
    rt.start()

    var rw = AsyncRwLock()
    assert_true(rw.try_write_raw())
    var rw_p = Pointer(to=rw).unsafe_origin_cast[MutUntrackedOrigin]()
    var bcast = Broadcast[Int, 4]()
    var rx = bcast.subscribe()
    var rx_p = Pointer(to=rx).unsafe_origin_cast[MutUntrackedOrigin]()

    var entered = Atomic[Int](0)
    var ent_p = Pointer(to=entered).unsafe_origin_cast[MutUntrackedOrigin]()

    def _w0(mut io: FiberIo[DefaultProactor]) raises {imm ent_p}:
        io.set_current_fiber_tag("wedged-sleep-0")
        _ = ent_p[].fetch_add[ordering=Ordering.release](1)
        io.sleep(Duration.secs(30))

    def _w1(mut io: FiberIo[DefaultProactor]) raises {imm ent_p, imm rw_p}:
        io.set_current_fiber_tag("wedged-rwlock-1")
        _ = ent_p[].fetch_add[ordering=Ordering.release](1)
        var g = io.async_op(rw_p[].read())
        g^.unlock()

    def _w2(mut io: FiberIo[DefaultProactor]) raises {imm ent_p, imm rx_p}:
        io.set_current_fiber_tag("wedged-bcast-0")
        _ = ent_p[].fetch_add[ordering=Ordering.release](1)
        _ = io.async_op(rx_p[].recv())

    var h0 = rt.spawn_fiber_on_shard(0, _w0)
    var h1 = rt.spawn_fiber_on_shard(1, _w1)
    var h2 = rt.spawn_fiber_on_shard(0, _w2)

    var spins = 0
    while entered.load[ordering=Ordering.acquire]() < 3 and spins < 10_000:
        sleep(0.0005)
        spins += 1
    assert_equal(entered.load[ordering=Ordering.acquire](), 3)
    sleep(0.005)

    var diag_buf = String()
    var outcome = rt.drain(Duration.zero(), Duration.ms(25), diag_buf)
    assert_false(outcome.graceful)
    assert_true("wedged-sleep-0" in diag_buf)
    assert_true("wedged-rwlock-1" in diag_buf)
    assert_true("wedged-bcast-0" in diag_buf)

    rw.write_unlock()
    bcast.close()
    _ = h0^
    _ = h1^
    _ = h2^
    _ = rx
    _ = bcast
    _ = rw
    _ = rt^


def _rw_writer_loop(
    mut io: FiberIo[DefaultProactor],
    rw_p: MutPointer[AsyncRwLock, MutUntrackedOrigin],
    a_p: MutPointer[Int, MutUntrackedOrigin],
    b_p: MutPointer[Int, MutUntrackedOrigin],
    ar_p: MutPointer[Atomic[Int], MutUntrackedOrigin],
    waker: ShardWaker,
    iters: Int,
) raises:
    for _ in range(iters):
        var wg = io.async_op(rw_p[].write().with_waker(waker))
        if ar_p[].load[ordering=Ordering.acquire]() != 0:
            abort("AsyncRwLock writer observed active readers!")
        a_p[] += 1
        io.yield_now()
        b_p[] += 1
        if ar_p[].load[ordering=Ordering.acquire]() != 0:
            abort("AsyncRwLock writer observed active readers after yield!")
        wg^.unlock()


def _rw_reader_loop(
    mut io: FiberIo[DefaultProactor],
    rw_p: MutPointer[AsyncRwLock, MutUntrackedOrigin],
    a_p: MutPointer[Int, MutUntrackedOrigin],
    b_p: MutPointer[Int, MutUntrackedOrigin],
    ar_p: MutPointer[Atomic[Int], MutUntrackedOrigin],
    waker: ShardWaker,
    iters: Int,
) raises:
    for _ in range(iters):
        var rg = io.async_op(rw_p[].read().with_waker(waker))
        _ = ar_p[].fetch_add[ordering=Ordering.acquire_release](1)
        if a_p[] != b_p[]:
            abort("AsyncRwLock reader observed torn state!")
        io.yield_now()
        if a_p[] != b_p[]:
            abort("AsyncRwLock reader observed torn state after yield!")
        _ = ar_p[].fetch_sub[ordering=Ordering.acquire_release](1)
        rg^.unlock()


def test_rwlock_multishard_async_contention_and_writer_fairness() raises:
    """Gap 3.1: Cross-shard async RwLock contention and zero writer starvation.
    """
    with Runtime[DefaultProactor](
        RuntimeConfig(num_p_shards=4, enable_heartbeat=False)
    ) as rt:
        var rw = AsyncRwLock()
        var val_a = 0
        var val_b = 0
        var active_readers = Atomic[Int](0)

        var rw_p = Pointer(to=rw).unsafe_origin_cast[MutUntrackedOrigin]()
        var a_p = Pointer(to=val_a).unsafe_origin_cast[MutUntrackedOrigin]()
        var b_p = Pointer(to=val_b).unsafe_origin_cast[MutUntrackedOrigin]()
        var ar_p = Pointer(to=active_readers).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        var w0 = rt[].waker(0)
        var w1 = rt[].waker(1)
        var w2 = rt[].waker(2)
        var w3 = rt[].waker(3)

        def _w0(
            mut io: FiberIo[DefaultProactor],
        ) raises {imm rw_p, imm a_p, imm b_p, imm ar_p, imm w0}:
            _rw_writer_loop(io, rw_p, a_p, b_p, ar_p, w0, 50)

        def _w1(
            mut io: FiberIo[DefaultProactor],
        ) raises {imm rw_p, imm a_p, imm b_p, imm ar_p, imm w1}:
            _rw_writer_loop(io, rw_p, a_p, b_p, ar_p, w1, 50)

        def _r2(
            mut io: FiberIo[DefaultProactor],
        ) raises {imm rw_p, imm a_p, imm b_p, imm ar_p, imm w2}:
            _rw_reader_loop(io, rw_p, a_p, b_p, ar_p, w2, 80)

        def _r3(
            mut io: FiberIo[DefaultProactor],
        ) raises {imm rw_p, imm a_p, imm b_p, imm ar_p, imm w3}:
            _rw_reader_loop(io, rw_p, a_p, b_p, ar_p, w3, 80)

        var h0 = rt[].spawn_fiber_on_shard(0, _w0)
        var h1 = rt[].spawn_fiber_on_shard(1, _w1)
        var h2 = rt[].spawn_fiber_on_shard(2, _r2)
        var h3 = rt[].spawn_fiber_on_shard(3, _r3)
        h0^.join()
        h1^.join()
        h2^.join()
        h3^.join()

        assert_equal(val_a, 100)
        assert_equal(val_b, 100)
        assert_equal(active_readers.load(), 0)
        assert_false(rw.is_locked())
        assert_equal(rw.waiter_count(), 0)

        # Writer starvation check under continuous readers
        var stop_readers = Atomic[UInt8](UInt8(0))
        var writer_done = Atomic[UInt8](UInt8(0))
        var sr_p = Pointer(to=stop_readers).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var wd_p = Pointer(to=writer_done).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        assert_true(rw.try_read_raw())

        def _cont_reader(
            mut io: FiberIo[DefaultProactor],
        ) raises {imm rw_p, imm sr_p, imm w0}:
            while sr_p[].load[ordering=Ordering.acquire]() == UInt8(0):
                if case .some(var rg) = rw_p[].try_read():
                    io.sleep(Duration.us(100))
                    rg^.unlock()
                else:
                    var rg2 = io.async_op(rw_p[].read().with_waker(w0))
                    rg2^.unlock()
                    io.yield_now()

        def _q_writer(
            mut io: FiberIo[DefaultProactor],
        ) raises {imm rw_p, imm wd_p, imm w1}:
            var wg = io.async_op(rw_p[].write().with_waker(w1))
            wd_p[].store[ordering=Ordering.release](UInt8(1))
            wg^.unlock()

        var hr = rt[].spawn_fiber_on_shard(0, _cont_reader)
        var hw = rt[].spawn_fiber_on_shard(1, _q_writer)
        var spins = 0
        while rw.waiter_count() == 0 and spins < 10_000:
            sleep(0.0002)
            spins += 1
        assert_true(rw.waiter_count() >= 1)
        assert_false(rw.try_read_raw())
        rw.read_unlock()

        var wspins = 0
        while writer_done.load[ordering=Ordering.acquire]() == UInt8(0):
            wspins += 1
            if wspins > 10_000:
                stop_readers.store[ordering=Ordering.release](UInt8(1))
                hr^.join()
                hw^.join()
                raise Error(
                    "AsyncRwLock writer starved under continuous readers"
                )
            sleep(0.0005)

        stop_readers.store[ordering=Ordering.release](UInt8(1))
        hw^.join()
        hr^.join()
        assert_false(rw.is_locked())
        assert_equal(rw.waiter_count(), 0)
        _ = writer_done
        _ = stop_readers
        _ = active_readers
        _ = val_a
        _ = val_b
        _ = rw


def test_rwlock_cancel_race_and_reader_unblock() raises:
    """Gap 3.1: Cancelling a blocked writer unblocks queued readers behind it,
    and concurrent WithStopToken / WithTimeout / unlock leaves lock consistent.
    """
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _sim_unblock(mut io: FiberIo[SimProactor]) raises:
        var rw = AsyncRwLock()
        var rw_p = Pointer(to=rw).unsafe_origin_cast[MutUntrackedOrigin]()
        assert_true(rw.try_read_raw())

        var w_stop = StopSource()
        var w_tok = w_stop.token()
        var r2_acquired = False
        var w1_stopped = False
        var r2_p = Pointer(to=r2_acquired).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var w1_p = Pointer(to=w1_stopped).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        var grp = IoGroup.for_io(io)

        def _w1(
            mut cio: FiberIo[SimProactor],
        ) raises {imm rw_p, imm w_tok, imm w1_p}:
            try:
                _ = cio.async_op_stoppable(rw_p[].write(), w_tok)
            except err:
                if err == IoError.STOPPED:
                    w1_p[] = True
                else:
                    raise err

        def _r2(mut cio: FiberIo[SimProactor]) raises {imm rw_p, imm r2_p}:
            var g = cio.async_op(rw_p[].read())
            r2_p[] = True
            cio.yield_now()
            g^.unlock()

        grp.spawn(io, _w1)
        io.yield_now()
        grp.spawn(io, _r2)
        io.yield_now()
        assert_equal(rw.waiter_count(), 2)
        assert_false(r2_acquired)

        _ = w_stop.request_stop(io.worker())
        io.yield_now()
        io.yield_now()
        assert_true(w1_stopped)
        assert_true(r2_acquired)

        rw.read_unlock()
        grp^.wait_all_raising(io)
        assert_false(rw.is_locked())
        assert_equal(rw.waiter_count(), 0)
        _ = w_tok
        _ = w1_p
        _ = r2_p
        _ = rw_p
        _ = w_stop
        _ = rw

    exec.run_fiber(_sim_unblock)
    _ = exec^
    _ = shard^

    with Runtime[DefaultProactor](
        RuntimeConfig(num_p_shards=3, enable_heartbeat=False)
    ) as rt:
        var rw = AsyncRwLock()
        var rw_p = Pointer(to=rw).unsafe_origin_cast[MutUntrackedOrigin]()
        var w0 = rt[].waker(0)
        var w1 = rt[].waker(1)

        for r_idx in range(25):
            var stop_src = StopSource()
            var ss_p = Pointer(to=stop_src).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            var tok = stop_src.token()
            var got_lock = Atomic[Int](0)
            var gl_p = Pointer(to=got_lock).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()

            assert_true(rw.try_write_raw())

            def _wait_stop(
                mut io: FiberIo[DefaultProactor],
            ) raises {imm rw_p, imm w0, imm tok, imm gl_p}:
                try:
                    var g = io.async_op_stoppable(
                        rw_p[].write().with_waker(w0), tok
                    )
                    _ = gl_p[].fetch_add[ordering=Ordering.relaxed](1)
                    g^.unlock()
                except err:
                    if err != IoError.STOPPED:
                        raise err

            def _wait_to(
                mut io: FiberIo[DefaultProactor],
            ) raises {imm rw_p, imm w1, imm gl_p}:
                try:
                    var g = io.async_op(
                        rw_p[].read().with_waker(w1)
                        | with_timeout(Duration.us(200))
                    )
                    _ = gl_p[].fetch_add[ordering=Ordering.relaxed](1)
                    g^.unlock()
                except err:
                    if err != IoError.TIMED_OUT and err != IoError.STOPPED:
                        raise err

            def _canceler(mut io: FiberIo[DefaultProactor]) raises {imm ss_p}:
                io.sleep(Duration.us(150))
                _ = ss_p[].request_stop(io.worker())

            var h0 = rt[].spawn_fiber_on_shard(0, _wait_stop)
            var h1 = rt[].spawn_fiber_on_shard(1, _wait_to)
            var h2 = rt[].spawn_fiber_on_shard(2, _canceler)
            sleep(0.00015 if (r_idx & 1) == 0 else 0.0004)
            rw.write_unlock()
            h0^.join()
            h1^.join()
            h2^.join()
            assert_false(rw.is_locked())
            assert_equal(rw.waiter_count(), 0)
            assert_equal(rw.reader_count(), 0)
            _ = got_lock
            _ = stop_src
        _ = rw


def test_broadcast_wraparound_lag_close_and_zero_alloc() raises:
    """Gap 3.1: Ring wraparound with non-trivial SendString, lag recovery, close draining,
    send-after-close, and steady-state `alloc_spy == 0`."""
    var spy = _ChallengerSpy(prefer_thread_spy=False)
    var spy_p = Pointer(to=spy).unsafe_origin_cast[MutUntrackedOrigin]()

    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _bcast_sim(mut io: FiberIo[SimProactor]) raises:
        var bcast = Broadcast[SendString, 4]()
        var slow_rx = bcast.subscribe()
        var sr_p = Pointer(to=slow_rx).unsafe_origin_cast[MutUntrackedOrigin]()

        for i in range(30):
            assert_true(bcast.send(SendString(String(t"msg-{i}"))))
        bcast.close()
        assert_false(bcast.send(SendString("after-close")))

        var slow_lag = io.async_op(sr_p[].recv())
        assert_true(slow_lag.is_lagged())
        assert_equal(slow_lag.lagged_count(), 26)

        for i in range(26, 30):
            var v = io.async_op(sr_p[].recv())
            assert_true(v.is_value())
            assert_equal(v^.take_value().value, String(t"msg-{i}"))

        assert_true(io.async_op(sr_p[].recv()).is_closed())
        assert_true(io.async_op(sr_p[].recv()).is_closed())
        _ = slow_rx
        _ = bcast

    exec.run_fiber(_bcast_sim)
    _ = exec^
    _ = shard^

    var rshard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var rexec = FiberExecutor(rshard)

    def _zero_alloc_body(mut io: FiberIo[DefaultProactor]) raises {imm spy_p}:
        var bcast = Broadcast[Int, 16]()
        var rx = bcast.subscribe()
        var rw = AsyncRwLock()

        for i in range(4):
            _ = bcast.send(i)
            assert_equal(io.async_op(rx.recv()).take_value(), i)
            var wg = io.async_op(rw.write())
            wg^.unlock()
            var rg = io.async_op(rw.read())
            rg^.unlock()

        if spy_p[].active:
            spy_p[].reset()

        for i in range(64):
            _ = bcast.send(i)
            assert_equal(io.async_op(rx.recv()).take_value(), i)
            var wg = io.async_op(rw.write())
            wg^.unlock()
            var rg = io.async_op(rw.read())
            rg^.unlock()

        if spy_p[].active:
            assert_equal(spy_p[].count(), UInt64(0))
        _ = rx
        _ = bcast
        _ = rw

    rexec.run_fiber(_zero_alloc_body)
    _ = rexec^
    _ = rshard^
    _ = spy^


struct _SmallBoxArg(Movable):
    var x: Int
    var y: Int

    def __init__(out self, x: Int, y: Int):
        self.x = x
        self.y = y


struct _OversizedBoxArg(Movable):
    var data: Array[UInt8, 4500]
    var tag: Int

    def __init__(out self, tag: Int):
        self.data = Array[UInt8, 4500](fill=UInt8(tag & 0xFF))
        self.tag = tag


def _run_6_overloads[I: Io](mut io: I, round_idx: Int) raises:
    var sum = 0
    var sp = Pointer(to=sum).unsafe_origin_cast[MutUntrackedOrigin]()
    var grp = IoGroup.for_io(io)

    def _f1(mut cio: I, var a: _SmallBoxArg) raises IoError {imm sp}:
        cio.yield_now()
        sp[] += a.x + a.y

    def _f2(mut cio: I, var a: _SmallBoxArg) raises {imm sp}:
        cio.yield_now()
        sp[] += a.x + a.y

    def _f3(mut cio: I, var a: _SmallBoxArg) {imm sp}:
        sp[] += a.x + a.y

    def _f4(mut cio: I) raises IoError {imm sp, imm round_idx}:
        cio.yield_now()
        sp[] += 10 + (round_idx & 3)

    def _f5(mut cio: I) raises {imm sp, imm round_idx}:
        cio.yield_now()
        sp[] += 20 + (round_idx & 3)

    def _f6(mut cio: I) {imm sp, imm round_idx}:
        sp[] += 30 + (round_idx & 3)

    grp.spawn(io, _SmallBoxArg(1, 2), _f1)
    grp.spawn(io, _SmallBoxArg(3, 4), _f2)
    grp.spawn(io, _SmallBoxArg(5, 6), _f3)
    grp.spawn(io, _f4)
    grp.spawn(io, _f5)
    grp.spawn(io, _f6)
    grp^.wait_all_raising(io)
    assert_equal(sum, 21 + 60 + 3 * (round_idx & 3))


def _run_oversized[I: Io](mut io: I, tag: Int) raises:
    var og = IoGroup.for_io(io)
    var got = 0
    var gp = Pointer(to=got).unsafe_origin_cast[MutUntrackedOrigin]()

    def _over(mut cio: I, var a: _OversizedBoxArg) raises {imm gp}:
        cio.yield_now()
        gp[] = a.tag + Int(a.data[4499])

    og.spawn(io, _OversizedBoxArg(tag), _over)
    og^.wait_all_raising(io)
    assert_equal(got, tag * 2)


def test_iogroup_all_6_overloads_and_oversized_steady_state_zero_alloc() raises:
    """Gap 3.2: Mixed oversized (> 4096 B) + steady-state 6 overloads with alloc_spy == 0.
    """
    var spy = _ChallengerSpy(prefer_thread_spy=True)
    var spy_p = Pointer(to=spy).unsafe_origin_cast[MutUntrackedOrigin]()

    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _fiber_probe(mut io: FiberIo[DefaultProactor]) raises {imm spy_p}:
        for r in range(4):
            _run_6_overloads(io, r)
            _run_oversized(io, 42 + r)

        if spy_p[].active:
            spy_p[].reset()
        for r in range(100):
            _run_6_overloads(io, r)
        if spy_p[].active:
            assert_equal(spy_p[].count(), UInt64(0))

    exec.run_fiber(_fiber_probe)
    _ = exec^
    _ = shard^

    var shard2 = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var pio = ProactorIo(shard2)
    for r in range(4):
        _run_6_overloads(pio, r)
        _run_oversized(pio, 33 + r)
    if spy.active:
        spy.reset()
    for r in range(100):
        _run_6_overloads(pio, r)
    if spy.active:
        assert_equal(spy.count(), UInt64(0))
    _ = pio^
    _ = shard2^
    _ = spy^


def test_1000_sequential_run_fiber_stack_pool_reuse() raises:
    """Gap 1.5: 1,000+ sequential `Runtime.run_fiber` calls across 2 shards with 0 StackPool churn.
    """
    var spy = _ChallengerSpy(prefer_thread_spy=False)

    with Runtime[DefaultProactor](
        RuntimeConfig(num_p_shards=2, enable_heartbeat=False)
    ) as rt:
        for s in range(2):
            for w in range(2):
                var wv = w

                def _warm(
                    mut io: FiberIo[DefaultProactor],
                ) raises {imm wv} -> Int:
                    io.yield_now()
                    return 100 + wv

                assert_equal(rt[].run_fiber(_warm, shard_idx=s), 100 + w)

        def _barrier(mut ctx: ComputeCtx) -> Int:
            return 1

        assert_equal(rt[].compute(_barrier, shard_idx=0), 1)
        assert_equal(rt[].compute(_barrier, shard_idx=1), 1)

        var p0 = StackPool.borrow_raw(
            rt[].shard_ref(0).fiber_stack_pool_ptr().value()
        )
        var p1 = StackPool.borrow_raw(
            rt[].shard_ref(1).fiber_stack_pool_ptr().value()
        )
        assert_equal(p0.total_allocated(), 1)
        assert_equal(p1.total_allocated(), 1)

        if spy.active:
            spy.reset()

        for i in range(1000):
            var s = i & 1
            var val = i

            def _job(mut io: FiberIo[DefaultProactor]) raises {imm val} -> Int:
                io.yield_now()
                return val * 2 + 1

            assert_equal(rt[].run_fiber(_job, shard_idx=s), i * 2 + 1)

        if spy.active:
            assert_equal(spy.count(), UInt64(0))

        assert_equal(rt[].compute(_barrier, shard_idx=0), 1)
        assert_equal(rt[].compute(_barrier, shard_idx=1), 1)
        assert_equal(p0.total_allocated(), 1)
        assert_equal(p1.total_allocated(), 1)
        assert_equal(p0.total_reclaimed(), 0)
        assert_equal(p1.total_reclaimed(), 0)
        assert_true(guard_registry_chunk_count() <= 1)
        _ = p0^
        _ = p1^

    _ = spy^


def test_task_priority_latency_vs_background_and_fallback() raises:
    """Gap 10.7: `TaskPriority.LATENCY` routes to P-shards, `BACKGROUND` to E-workers.
    """
    with Runtime[DefaultProactor](
        RuntimeConfig(num_p_shards=2, num_e_workers=2, enable_heartbeat=True)
    ) as rt:
        for _ in range(12):

            def _lat(mut ctx: ComputeCtx) -> Int:
                return Int(ctx.worker_id)

            def _bg(mut ctx: ComputeCtx) -> Int:
                return Int(ctx.worker_id)

            assert_true(
                rt[].compute(_lat, shard_idx=1, priority=TaskPriority.LATENCY)
                < 2
            )
            assert_true(
                rt[].compute(_bg, shard_idx=0, priority=TaskPriority.BACKGROUND)
                >= 2
            )

    with Runtime[DefaultProactor](
        RuntimeConfig(num_p_shards=2, num_e_workers=0, enable_heartbeat=False)
    ) as rt2:

        def _bg_fb(mut ctx: ComputeCtx) -> Int:
            return Int(ctx.worker_id)

        assert_true(
            rt2[].compute(_bg_fb, shard_idx=1, priority=TaskPriority.BACKGROUND)
            < 2
        )


struct _SimPingState(Defaultable, not Movable):
    var header: IntrusiveOpHeader
    var world: MutPointer[SimShardWorld, MutUntrackedOrigin]
    var shard_id: Int
    var hops: Int
    var max_hops: Int
    var use_mpsc: Bool
    var done: Bool

    def __init__(out self):
        self.header = IntrusiveOpHeader()
        self.world = MutPointer[SimShardWorld, MutUntrackedOrigin](
            unsafe_from_address=8
        )
        self.shard_id = 0
        self.hops = 0
        self.max_hops = 0
        self.use_mpsc = False
        self.done = False


def _sim_ping_cb(
    hdr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var st = hdr.unsafe_bitcast[_SimPingState]()
    st[].hops += 1
    if st[].hops >= st[].max_hops:
        st[].done = True
        return
    var nxt = (st[].shard_id + 1) % 3
    var src = st[].shard_id
    st[].shard_id = nxt
    if st[].use_mpsc:
        _ = st[].world[].send_mpsc(nxt, hdr)
    else:
        _ = st[].world[].send_spsc(src, nxt, hdr)


def _run_sim_world_trace(
    seed: UInt64,
) raises -> Tuple[UInt64, UInt64, Int, Int]:
    var faults = SimFaultConfig(
        tail_spike_pct=25,
        tail_spike_max_ns=2000,
        sched_shuffle_pct=60,
        fault_mask=FAULT_SCHED_SHUFFLE | FAULT_TAIL_SPIKE,
    )
    var cfg = SimShardWorldConfig(
        num_shards=3,
        seed=seed,
        faults=faults.copy(),
        proactor_config=ProactorConfig(seed=seed, sim_faults=faults),
        spsc_min_delay_ns=100,
        spsc_max_delay_ns=4000,
        mpsc_min_delay_ns=250,
        mpsc_max_delay_ns=7000,
        heartbeat_interval_ns=50_000,
    )
    var world = SimShardWorld(cfg^)
    var wp = Pointer(to=world).unsafe_origin_cast[MutUntrackedOrigin]()

    var s0 = _SimPingState()
    s0.header.reset(OpKind.TASK, _sim_ping_cb)
    s0.world = wp
    s0.shard_id = 0
    s0.max_hops = 12
    s0.use_mpsc = False

    var s1 = _SimPingState()
    s1.header.reset(OpKind.TASK, _sim_ping_cb)
    s1.world = wp
    s1.shard_id = 1
    s1.max_hops = 12
    s1.use_mpsc = True

    _ = world.send_spsc(
        2,
        0,
        Pointer(to=s0)
        .unsafe_bitcast[IntrusiveOpHeader]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    _ = world.send_mpsc(
        1,
        Pointer(to=s1)
        .unsafe_bitcast[IntrusiveOpHeader]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )

    var steps = 0
    while (not s0.done or not s1.done) and steps < 5000:
        _ = world.step(UInt64(10_000))
        if (steps % 5) == 0:
            _ = world.inject_heartbeat_tick()
        steps += 1

    assert_true(s0.done)
    assert_true(s1.done)
    var digest = world.trace_digest
    var vnow = world.global_now_ns
    var spsc_del = world.spsc_delivered_count()
    var mpsc_del = world.mpsc_delivered_count()
    world.assert_all_invariants()
    _ = s0
    _ = s1
    _ = world^
    return (digest, vnow, spsc_del, mpsc_del)


def test_sim_shard_world_spsc_mpsc_latency_determinism() raises:
    """Gap 12.1: Bit-identical SimShardWorld trace across same seed, distinct across seeds.
    """
    var r1_a = _run_sim_world_trace(UInt64(0x1234_5678_9ABC_DEF0))
    var r1_b = _run_sim_world_trace(UInt64(0x1234_5678_9ABC_DEF0))
    assert_equal(r1_a[0], r1_b[0])
    assert_equal(r1_a[1], r1_b[1])
    assert_equal(r1_a[2], r1_b[2])
    assert_equal(r1_a[3], r1_b[3])

    var seen = List[UInt64]()
    seen.append(r1_a[0])
    for s in range(1, 6):
        var rx = _run_sim_world_trace(UInt64(0x1000 * s + 7))
        for prev in seen:
            assert_true(rx[0] != prev)
        seen.append(rx[0])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
