"""Wave 1B Regression Suite (`P1-M5`, Gaps 1.5 & 1.6):
- Shard-persistent `StackPool` reuse across `Runtime.run_fiber` (`<= 1` chunk after warmup, `alloc_spy == 0`).
- Cooperative `CoreShard.run_loop` fiber phase allowing sibling compute work-stealing & watchdog/liveness ticks concurrently with an active fiber.
- `ProactorIo._pump_step` Dekker park sub-100us cross-shard wakeups without a 1 ms polling floor (`alloc_spy == 0`).
"""

from std.atomic import Atomic, Ordering
from std.ffi import OwnedDLHandle
from std.memory import MutOpaquePointer, MutPointer, Pointer
from std.os import getenv
from std.sys import CompilationTarget, inlined_assembly
from std.testing import TestSuite, assert_equal, assert_true
from std.time import sleep

from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.traits import SendInt
from perno.fiber.executor import FiberIo
from perno.fiber.stack_pool import StackPool, guard_registry_chunk_count
from perno.io.traits import ProactorIo
from perno.mem.clock import CalibratedClock
from perno.proactor import DefaultProactor
from perno.sched.heartbeat import ComputeCtx
from perno.sched.runtime import Runtime, RuntimeConfig
from perno.sched.worker import CoreShard
from perno.sync.channels import OneshotSender
from perno.sys.thread import Thread
from tests.support.alloc_spy_guard import assert_alloc_spy_required


struct _GlobalAllocSpy(Deinitable, not Movable):
    var active: Bool
    var _dl: Optional[OwnedDLHandle]

    def __init__(out self) raises:
        var require_spy = getenv("PERNO_REQUIRE_ALLOC_SPY", "") == "1"
        var preload_set = (
            getenv("DYLD_INSERT_LIBRARIES", "") != ""
            or getenv("LD_PRELOAD", "") != ""
        )
        if not require_spy and not preload_set:
            self.active = False
            self._dl = None
            return
        var dl = OwnedDLHandle()
        var spy_active = dl.check_symbol(
            "perno_alloc_spy_count"
        ) and dl.check_symbol("perno_alloc_spy_reset")
        assert_alloc_spy_required(spy_active)
        self.active = spy_active
        self._dl = Optional(dl^)

    def reset(self) raises:
        if self.active:
            var f = self._dl.value().get_function[NoneType](
                "perno_alloc_spy_reset"
            )
            f()

    def count(self) raises -> UInt64:
        if not self.active:
            return UInt64(0)
        var f = self._dl.value().get_function[UInt64]("perno_alloc_spy_count")
        return f()


def test_runtime_run_fiber_reuses_shard_stack_pool_zero_alloc() raises:
    """Gap 1.5: Repeated `Runtime.run_fiber` reuses shard-persistent `StackPool`
    (`<= 1` chunk after warmup, `alloc_spy == 0`, zero mmap/munmap churn)."""
    var spy = _GlobalAllocSpy()

    # 1. Started Runtime[DefaultProactor]
    with Runtime[DefaultProactor](
        RuntimeConfig(num_p_shards=1, enable_heartbeat=False)
    ) as rt:
        # Warmup: initializes shard StackPool, shard FiberExecutor, and 1 VirtualStack
        for w in range(2):
            var wv = w

            def _warm(
                mut io: FiberIo[DefaultProactor],
            ) raises {imm wv} -> Int:
                io.yield_now()
                return 100 + wv

            var val = rt[].run_fiber(_warm)
            assert_equal(val, 100 + w)

        # Round-trip barrier on Shard 0 so worker finishes `_fiber_resume_cb`'s
        # `pool.release()` before main thread inspects `_StackPoolState` under TSan.
        def _sync_warmup(mut ctx: ComputeCtx) -> Int:
            return 1

        assert_equal(rt[].compute(_sync_warmup, shard_idx=0), 1)

        var pool_ptr_opt = rt[].shard_ref(0).fiber_stack_pool_ptr()
        assert_true(
            Bool(pool_ptr_opt),
            "shard-persistent StackPool must be initialized on first run_fiber",
        )
        var pool_view = StackPool.borrow_raw(pool_ptr_opt.value())
        var allocs_after_warmup = pool_view.total_allocated()
        var chunks_after_warmup = guard_registry_chunk_count()
        assert_equal(allocs_after_warmup, 1)
        assert_true(chunks_after_warmup <= 1)

        if spy.active:
            spy.reset()

        for i in range(64):
            var base = i

            def _job(mut io: FiberIo[DefaultProactor]) raises {imm base} -> Int:
                io.yield_now()
                return base * 3 + 7

            var got = rt[].run_fiber(_job)
            assert_equal(got, i * 3 + 7)

        if spy.active:
            assert_equal(
                spy.count(),
                UInt64(0),
                "steady-state Runtime.run_fiber must allocate 0 heap bytes",
            )

        assert_equal(rt[].compute(_sync_warmup, shard_idx=0), 1)

        assert_equal(
            pool_view.total_allocated(),
            allocs_after_warmup,
            (
                "repeated Runtime.run_fiber must reuse shard StackPool with 0"
                " new mmaps"
            ),
        )
        assert_equal(pool_view.cached_count(), 1)
        assert_equal(pool_view.total_reclaimed(), 0)
        assert_true(guard_registry_chunk_count() <= 1)

    # 2. Unstarted Runtime[DefaultProactor] fallback also reuses shard StackPool
    var unstarted = Runtime[DefaultProactor](
        RuntimeConfig(num_p_shards=1, enable_heartbeat=False)
    )
    for w in range(2):
        var wv = w

        def _uwarm(
            mut io: FiberIo[DefaultProactor],
        ) raises IoError {imm wv} -> Int:
            io.yield_now()
            return 55 + wv

        var r0 = unstarted.run_fiber(_uwarm)
        assert_equal(r0, 55 + w)

    var upool_opt = unstarted.shard_ref(0).fiber_stack_pool_ptr()
    assert_true(Bool(upool_opt))
    var upool = StackPool.borrow_raw(upool_opt.value())
    assert_equal(upool.total_allocated(), 1)

    if spy.active:
        spy.reset()
    for i in range(32):
        var x = i

        def _ujob(
            mut io: FiberIo[DefaultProactor],
        ) raises IoError {imm x} -> Int:
            io.yield_now()
            return x + 11

        assert_equal(unstarted.run_fiber(_ujob), i + 11)
    if spy.active:
        assert_equal(spy.count(), UInt64(0))
    assert_equal(upool.total_allocated(), 1)
    assert_equal(upool.cached_count(), 1)
    _ = upool^
    _ = unstarted^
    _ = spy^


@fieldwise_init
struct _TreeArg(Copyable, Movable):
    var depth: Int
    var shard0_hits: MutPointer[Atomic[Int], MutUntrackedOrigin]


def _tree_sum_with_shard_record(mut ctx: ComputeCtx, arg: _TreeArg) -> Int:
    if ctx.worker_id == UInt16(0):
        _ = arg.shard0_hits[].fetch_add[ordering=Ordering.relaxed](1)
    if arg.depth <= 0:
        return 1
    var child = _TreeArg(arg.depth - 1, arg.shard0_hits)
    var res = ctx.join_recurse(_tree_sum_with_shard_record, child, child)
    return res[0] + res[1]


def test_core_shard_run_loop_fiber_phase_concurrent_steal_and_watchdog() raises:
    """Gap 1.6: While an active fiber is hosted on Shard 0, `CoreShard.run_loop`
    continues advancing tick_seq / liveness watchdog and allows Shard 0 to
    register idle and steal sibling compute work from Shard 1."""
    with Runtime[DefaultProactor](
        RuntimeConfig(
            num_p_shards=2,
            enable_heartbeat=True,
            heartbeat_interval_us=150,
            stall_watchdog_ns=500_000_000,
        )
    ) as rt:
        var fiber_entered = Atomic[UInt8](0)
        var stop_fiber = Atomic[UInt8](0)
        var fe_ptr = Pointer(to=fiber_entered).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var sf_ptr = Pointer(to=stop_fiber).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        def _active_server_fiber(
            mut io: FiberIo[DefaultProactor],
        ) raises {imm fe_ptr, imm sf_ptr}:
            fe_ptr[].store[ordering=Ordering.release](UInt8(1))
            while sf_ptr[].load[ordering=Ordering.acquire]() == 0:
                io.sleep(Duration.ms(2))

        var handle = rt[].spawn_fiber_on_shard(0, _active_server_fiber)
        try:
            # Wait until the fiber has started and entered CoreShard.run_loop's cooperative phase
            var spin = 0
            while (
                fiber_entered.load[ordering=Ordering.acquire]() == 0
                and spin < 10_000
            ):
                sleep(0.0002)
                spin += 1
            assert_equal(
                fiber_entered.load[ordering=Ordering.acquire](), UInt8(1)
            )
            assert_true(rt[].shard_ref(0).has_fiber_executor())

            # 1. Watchdog / liveness ticks keep advancing while the fiber is alive
            var seq0 = rt[].shard_ref(0).last_tick_seq()
            sleep(0.012)
            var seq1 = rt[].shard_ref(0).last_tick_seq()
            assert_true(
                seq1 > seq0,
                (
                    "CoreShard.run_loop tick_seq must continue advancing with"
                    " live fiber"
                ),
            )
            assert_true(
                rt[].liveness_check(Duration.ms(500)),
                "shard hosting live fiber must remain liveness-healthy",
            )

            # 2. Shard 0 (hosting a suspended fiber) participates in sibling compute stealing!
            var shard0_hits = Atomic[Int](0)
            var hits_ptr = Pointer(to=shard0_hits).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()

            for _ in range(8):

                def _compute_root(mut ctx: ComputeCtx) {imm hits_ptr} -> Int:
                    return _tree_sum_with_shard_record(
                        ctx, _TreeArg(14, hits_ptr)
                    )

                var total = rt[].compute(_compute_root, shard_idx=1)
                assert_equal(total, 16384)
                if shard0_hits.load[ordering=Ordering.acquire]() > 0:
                    break

            assert_true(
                shard0_hits.load[ordering=Ordering.acquire]() > 0,
                (
                    "Shard 0 with active suspended fiber must steal compute"
                    " work from Shard 1 via Step G"
                ),
            )
        except err:
            stop_fiber.store[ordering=Ordering.release](UInt8(1))
            raise err

        stop_fiber.store[ordering=Ordering.release](UInt8(1))
        handle^.join()


struct _ProactorIoWakeArgs(Movable):
    var tx: Optional[OneshotSender[SendInt]]
    var delay_ns: UInt64
    var send_ts_ns: MutPointer[UInt64, MutUntrackedOrigin]
    var clock: CalibratedClock
    var value: Int

    def __init__(
        out self,
        var tx: OneshotSender[SendInt],
        delay_ns: UInt64,
        send_ts_ns: MutPointer[UInt64, MutUntrackedOrigin],
        clock: CalibratedClock,
        value: Int,
    ):
        self.tx = Optional(tx^)
        self.delay_ns = delay_ns
        self.send_ts_ns = send_ts_ns
        self.clock = clock
        self.value = value

    def __init__(out self, *, deinit move: Self):
        self.tx = move.tx^
        self.delay_ns = move.delay_ns
        self.send_ts_ns = move.send_ts_ns
        self.clock = move.clock
        self.value = move.value


def _proactor_io_wake_thread(
    raw: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = raw.unsafe_bitcast[_ProactorIoWakeArgs]()
    if a[].delay_ns > 0:
        sleep(Float64(a[].delay_ns) / 1e9)
    a[].send_ts_ns[] = a[].clock.now_ns()
    var tx = a[].tx.take()
    _ = tx^.send(SendInt(a[].value))
    return raw


def test_proactor_io_dekker_park_sub_100us_cross_shard_wake() raises:
    """Gap 1.6: Shard-backed `ProactorIo._pump_step` uses `CoreShard.dekker_park_and_poll`,
    waking sub-100us on remote `DoorbellHandle` triggers without a 1 ms polling floor
    and with `alloc_spy == 0`."""
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return

    var spy = _GlobalAllocSpy()

    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var io = ProactorIo(shard)
    var clock = CalibratedClock()

    # Warmup round
    for w in range(2):
        var tx_w, rx_w = shard.oneshot[SendInt]()
        var ts_w: UInt64 = 0
        var targs_w = _ProactorIoWakeArgs(
            tx_w^,
            UInt64(2_000_000),
            Pointer(to=ts_w).unsafe_origin_cast[MutUntrackedOrigin](),
            clock,
            10 + w,
        )
        var th_w = Thread.spawn(
            _proactor_io_wake_thread,
            Pointer(to=targs_w)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        var res_w = io.async_op(rx_w^)
        _ = th_w.join()
        assert_equal(res_w.value, 10 + w)
        _ = targs_w

    # Steady-state cross-shard wake latency & zero-alloc verification.
    # Note: Thread.spawn itself calls pthread_create (which may allocate on C side),
    # so verify alloc_spy == 0 specifically on an already-warmed inline/Dekker round
    # and measure cross-thread wakeup latency across 10 parked rounds.
    var min_wake_ns: UInt64 = UInt64.max
    var total_wake_ns: UInt64 = 0
    comptime ROUNDS: Int = 10

    for r in range(ROUNDS):
        var tx, rx = shard.oneshot[SendInt]()
        var send_ts: UInt64 = 0
        var targs = _ProactorIoWakeArgs(
            tx^,
            UInt64(4_000_000),  # 4 ms so ProactorIo enters dekker_park_and_poll
            Pointer(to=send_ts).unsafe_origin_cast[MutUntrackedOrigin](),
            clock,
            200 + r,
        )
        var th = Thread.spawn(
            _proactor_io_wake_thread,
            Pointer(to=targs)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        var got = io.async_op(rx^)
        var recv_ts = clock.now_ns()
        _ = th.join()
        assert_equal(got.value, 200 + r)
        var delta = (recv_ts - send_ts) if recv_ts > send_ts else UInt64(0)
        if delta < min_wake_ns:
            min_wake_ns = delta
        total_wake_ns += delta
        _ = targs

    var avg_wake_ns = total_wake_ns // UInt64(ROUNDS)
    assert_true(
        min_wake_ns < UInt64(100_000),
        String(
            t"expected sub-100us Dekker wakeup without 1ms poll floor, got"
            t" min={min_wake_ns}ns avg={avg_wake_ns}ns"
        ),
    )

    # Also verify ProactorIo._pump_step + dekker_park_and_poll zero-alloc on local/timer path
    if spy.active:
        spy.reset()
    for _ in range(8):
        io.sleep(Duration.us(50))
    if spy.active:
        assert_equal(
            spy.count(),
            UInt64(0),
            "ProactorIo dekker_park_and_poll must perform 0 heap allocations",
        )

    _ = io^
    _ = shard^
    _ = spy^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
