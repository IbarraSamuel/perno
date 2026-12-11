"""User-perspective downstream `.mojoc` consumer test suite.

Designed to run from an isolated temporary directory with ONLY `-I <dir>`
pointing at a directory containing `perno.mojoc` (zero access to raw `.mojo`
source files), under both `mojo run` and `mojo build -O3` with `alloc_spy == 0`.
"""

from std.benchmark import keep
from std.collections import Array
from std.ffi import OwnedDLHandle
from std.memory import Pointer
from std.os import getenv
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from perno import (
    Duration,
    FiberIo,
    IoError,
    IoGroup,
    LocalRc,
    Runtime,
    RuntimeConfig,
    SockAddr,
    StopSource,
    StopToken,
    TcpListener,
    TcpStream,
    TimeoutStopGuard,
    run,
    sim_run,
)
from perno._compat import PERNO_VERSION, TESTED_MOJO_MIN_VERSION
from perno.bytes import Bytes, BytesMut, find_crlf_crlf, validate_utf8
from perno.experimental import UringTier as ExpUringTier
from perno.introspect import HdrLatencyHistogram
from perno.resilience import (
    GcraRateLimiter,
    RateLimitDecision,
    RetryPolicy,
    TokenBucket,
    delay_by,
    fallback,
    fallback_to,
    hedged_race,
    hedged_with,
    race,
    recover,
    recover_with,
    retry,
    sleep_stoppable,
    timeout,
    timeout_after,
)
from perno.spi import (
    AT_REMOVEDIR,
    AnyIo,
    BufLease,
    BufferRecycler,
    CidrRange,
    ClosingTempFile,
    ComputeCtx,
    CoreMpscChannel,
    CoreShard,
    DEFAULT_SLAB_STATS,
    DefaultProactor,
    FiberExecutor,
    IoBufferDomain as SpiIoBufferDomain,
    Just,
    JustError,
    NoopProactor as SpiNoopProactor,
    O_EXCL,
    Proactor,
    SendInt,
    SimProactor,
    SlabAllocator,
    SleepSender,
    SpinLock,
    StatsSlabAllocator,
    Then,
    TickPollHook as SpiTickPollHook,
    WithStopToken,
    constant_time_eq,
    fill_random,
    group,
    let_value,
    pipe,
    remove_file_at,
    run_fiber,
    secure_zero,
    then,
    with_default_runtime,
    with_stop_token,
)


def _inc(var x: Int) -> Int:
    return x + 1


def _recover_20(err: IoError) -> Int:
    return 20


def _tag_101(var unit: NoneType) -> Int:
    _ = unit
    return 101


def _tag_202(var unit: NoneType) -> Int:
    _ = unit
    return 202


def _sum3(var t: Tuple[Int, Int, Int]) -> Int:
    return t[0] + t[1] + t[2]


def _sum_grouped(var t: Tuple[Tuple[Int, Int], Int]) -> Int:
    return t[0][0] + t[0][1] + t[1]


def _mul2_sender(var x: Int) -> Just[Int]:
    return Just[Int](x * 2)


struct _ConsumerRecycler(BufferRecycler, Defaultable):
    var count: Int
    var sum_bids: Int

    def __init__(out self):
        self.count = 0
        self.sum_bids = 0

    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        self.count += 1
        self.sum_bids += Int(bid)


def _pass_lease(var lease: BufLease) -> BufLease:
    return lease^


def _forward_lease_sender(var lease: BufLease) -> Just[BufLease]:
    return Just[BufLease](lease^)


def _run_prelude_tcp_echo[P: Proactor](mut rt: Runtime[P]) raises -> Int:
    def _echo_demo(mut io: FiberIo[P]) raises -> Int:
        with TcpListener.bind(io, SockAddr.localhost(0)).closing(
            io
        ) as listener:
            var addr = listener[].local_addr()
            var grp = IoGroup.for_io(io)
            var echoed = 0

            def _server(
                mut sio: FiberIo[P],
            ) raises {var listener, mut echoed}:
                with listener[].accept(sio).closing(sio) as conn:
                    var rstream = conn[].recv_stream()
                    while case .some(var chunk) = rstream.next_scoped(sio):
                        with chunk^ as data:
                            echoed += conn[].send_all(sio, data)

            grp.spawn(io, _server)

            with TcpStream.connect(io, addr).closing(io) as client:
                _ = client[].send_all(io, "perno-mojoc")
                var reply = List[UInt8](length=11, fill=UInt8(0))
                client[].recv_exact(io, Span(reply))
                assert_equal(
                    StringSpan(unsafe_from_utf8=Span(reply)), "perno-mojoc"
                )

            grp^.wait_all_raising(io)
            return echoed

    return rt.run_fiber(_echo_demo)


def test_mojoc_prelude_tcp_echo() raises:
    """Verify top-level prelude TCP echo via `with_default_runtime` (`io_uring` / `epoll` / `kqueue`) + `Closing*`.
    """
    assert_equal(
        with_default_runtime[Int, _run_prelude_tcp_echo](
            RuntimeConfig(num_p_shards=1)
        ),
        11,
    )


def _run_prelude_runtime_compute[
    P: Proactor
](mut rt: Runtime[P]) raises -> Tuple[Int, Int]:
    def _sum_chunk(lo: Int, hi: Int) -> Int:
        var acc = 0
        for i in range(lo, hi):
            acc += i
        return acc

    def _add(a: Int, b: Int) -> Int:
        return a + b

    var total = rt.parallel_reduce(0, 10_000, 0, _sum_chunk, _add)

    def _fork_join(mut ctx: ComputeCtx) {imm total} -> Int:
        def _left(mut c: ComputeCtx) {imm total} -> Int:
            return total // 2

        def _right(mut c: ComputeCtx) {imm total} -> Int:
            return total - total // 2

        var pair = ctx.join_pure(_left, _right)
        return pair[0] + pair[1]

    var checked = rt.compute(_fork_join)
    return (total, checked)


def test_mojoc_prelude_runtime_compute() raises:
    """Verify `with_default_runtime`, `parallel_reduce`, and `Runtime.compute` via `perno.mojoc`.
    """
    var res = with_default_runtime[
        Tuple[Int, Int], _run_prelude_runtime_compute
    ](RuntimeConfig(num_p_shards=2))
    var expected = (10_000 * 9_999) // 2
    assert_equal(res[0], expected)
    assert_equal(res[1], expected)


def test_mojoc_prelude_sim_proactor_dst() raises:
    """Verify deterministic virtual time and zero leaks on `SimProactor` via `perno.mojoc`.
    """
    var sim_shard = CoreShard[SimProactor](shard_id=UInt16(1))

    def _sim_app(mut io: FiberIo[SimProactor]) raises -> Int:
        io.sleep(Duration.secs(5))
        return 77

    var res = run_fiber(sim_shard, _sim_app)
    assert_equal(res, 77)
    assert_true(
        sim_shard.proactor_ref().virtual_now_ns >= Duration.secs(5).as_ns()
    )
    assert_true(sim_shard.proactor_ref().verify_zero_leaks())


def _run_zero_alloc_hot_paths[P: Proactor](mut rt: Runtime[P]) raises -> Int:
    var dl = OwnedDLHandle()
    var thread_spy = dl.check_symbol(
        "perno_alloc_spy_thread_count"
    ) and dl.check_symbol("perno_alloc_spy_thread_reset")
    var spy_active = thread_spy or (
        dl.check_symbol("perno_alloc_spy_count")
        and dl.check_symbol("perno_alloc_spy_reset")
    )
    var require_spy = getenv("PERNO_REQUIRE_ALLOC_SPY", "") == "1"
    if require_spy:
        assert_true(
            spy_active,
            (
                "PERNO_REQUIRE_ALLOC_SPY=1 set but libperno_alloc_spy was not"
                " loaded!"
            ),
        )

    # 1. Warm Layer-0 CoreShard.block_on + SlabAllocator + FiberExecutor before arming spy.
    var shard = CoreShard[P]()
    assert_equal(shard.block_on(Then(Just[Int](41), _inc)), 42)

    var slab = SlabAllocator(UInt16(0))
    if case .some(warm_ptr) = slab.alloc_class(0):
        slab.free_class(0, warm_ptr)

    var exec = FiberExecutor(shard)

    def _noop_fiber(mut io: FiberIo[P]) -> Int:
        return 1

    assert_equal(exec.run_fiber(_noop_fiber), 1)

    # Verify pre-stopped `WithStopToken(SleepSender(10s))` cancels immediately without waiting 10s.
    var cancel_src = StopSource()
    var wh = shard.worker_handle()
    _ = cancel_src.request_stop(wh)
    with assert_raises():
        shard.block_on(
            WithStopToken(SleepSender(Duration.secs(10)), cancel_src.token())
        )
    assert_true(cancel_src.stop_requested())

    if spy_active:
        var reset_fn = dl.get_function[NoneType](
            "perno_alloc_spy_thread_reset"
        ) if thread_spy else dl.get_function[NoneType]("perno_alloc_spy_reset")
        var count_fn = dl.get_function[UInt64](
            "perno_alloc_spy_thread_count"
        ) if thread_spy else dl.get_function[UInt64]("perno_alloc_spy_count")

        # Live probe: verify alloc_spy genuinely intercepts heap allocations.
        reset_fn()
        var spy_probe = List[Int](capacity=32)
        spy_probe.append(1)
        keep(spy_probe.unsafe_ptr())
        assert_true(
            count_fn() > UInt64(0),
            "alloc_spy failed to intercept List heap allocation!",
        )
        _ = spy_probe^

        # 1a. Layer-0 P2300 sender pipeline + WithStopToken: 0 heap allocs.
        var live_src = StopSource()
        reset_fn()
        var acc = 0
        for i in range(256):
            acc += shard.block_on(
                WithStopToken(Then(Just[Int](i), _inc), live_src.token())
            )
        assert_equal(acc, (256 * 257) // 2)
        assert_true(not live_src.stop_requested())
        var l0_allocs = count_fn()
        assert_equal(
            l0_allocs,
            UInt64(0),
            String(t"Layer-0 via .mojoc allocated {l0_allocs} times!"),
        )

        # 1b. SlabAllocator hot alloc/free loop: 0 heap allocs.
        reset_fn()
        for _ in range(512):
            if case .some(p) = slab.alloc_class(0):
                slab.free_class(0, p)
            else:
                assert_true(False, "SlabAllocator.alloc_class(0) returned None")
        var slab_allocs = count_fn()
        assert_equal(
            slab_allocs,
            UInt64(0),
            String(t"SlabAllocator via .mojoc allocated {slab_allocs} times!"),
        )

        # 1c. Warm FiberExecutor spawn+run+recycle loop: 0 heap allocs.
        reset_fn()
        var fiber_sum = 0
        for _ in range(256):
            fiber_sum += exec.run_fiber(_noop_fiber)
        assert_equal(fiber_sum, 256)
        var fiber_allocs = count_fn()
        assert_equal(
            fiber_allocs,
            UInt64(0),
            String(t"FiberExecutor via .mojoc allocated {fiber_allocs} times!"),
        )
        return fiber_sum
    else:
        assert_equal(shard.block_on(Then(Just[Int](41), _inc)), 42)
        if case .some(p) = slab.alloc_class(0):
            slab.free_class(0, p)
        assert_equal(exec.run_fiber(_noop_fiber), 1)
        return 256


def test_mojoc_zero_alloc_hot_paths() raises:
    """Verify `alloc_spy == 0` across Layer-0, `SlabAllocator`, and `FiberExecutor` via `.mojoc` under `with_default_runtime`.
    """
    assert_equal(
        with_default_runtime[Int, _run_zero_alloc_hot_paths](
            RuntimeConfig(num_p_shards=1, enable_heartbeat=False)
        ),
        256,
    )


def test_mojoc_hybrid_slab_allocator() raises:
    """Verify default `SlabAllocator()` (`STATS=False`) and `StatsSlabAllocator()`/`SlabAllocator[STATS=True]()` coexist via `.mojoc` without `-D PERNO_SLAB_STATS=1`.
    """
    comptime assert DEFAULT_SLAB_STATS == False
    comptime assert SlabAllocator[].STATS == False
    comptime assert SlabAllocator[STATS=True].STATS == True
    comptime assert StatsSlabAllocator.STATS == True

    var fast_slab = SlabAllocator(UInt16(0))
    var stats_slab = StatsSlabAllocator(UInt16(1))
    var explicit_stats = SlabAllocator[STATS=True](UInt16(2))

    guard case .some(fp) = fast_slab.alloc_class(0) else:
        raise Error("fast_slab.alloc_class(0) failed")
    guard case .some(sp) = stats_slab.alloc_class(0) else:
        raise Error("stats_slab.alloc_class(0) failed")
    guard case .some(ep) = explicit_stats.alloc[UInt64]() else:
        raise Error("explicit_stats.alloc[UInt64]() failed")
    ep[] = UInt64(42)

    var fast_seg = SlabAllocator[].segment_for_ptr(fp)
    var stats_seg = StatsSlabAllocator.segment_for_ptr(sp)
    var exp_seg = SlabAllocator[STATS=True].segment_for_ptr(
        ep.unsafe_bitcast[NoneType]()
    )

    # Default SlabAllocator (`STATS=False`) does zero counter updates.
    assert_equal(fast_slab.local_allocs(), 0)
    assert_equal(fast_seg[].free_count, fast_seg[].capacity)

    # StatsSlabAllocator & SlabAllocator[STATS=True] track exact stats without `-D`.
    assert_equal(stats_slab.local_allocs(), 1)
    assert_equal(stats_seg[].free_count, stats_seg[].capacity - UInt32(1))
    assert_equal(explicit_stats.local_allocs(), 1)
    assert_equal(exp_seg[].free_count, exp_seg[].capacity - UInt32(1))

    fast_slab.free_class(0, fp)
    stats_slab.free_class(0, sp)
    explicit_stats.free_typed(ep)

    assert_equal(stats_seg[].free_count, stats_seg[].capacity)
    assert_equal(exp_seg[].free_count, exp_seg[].capacity)
    assert_equal(fast_slab.local_frees(), 0)
    assert_equal(stats_slab.local_frees(), 1)
    assert_equal(explicit_stats.local_frees(), 1)

    # Verify generic `CoreMpscChannel.send_slab`/`try_recv_slab` works for both modes via `.mojoc`.
    var ch = CoreMpscChannel[SendInt]()
    assert_true(ch.send_slab(fast_slab, SendInt(10)))
    assert_true(ch.send_slab(stats_slab, SendInt(20)))
    assert_equal(stats_slab.local_allocs(), 2)
    var r1 = ch.try_recv_slab(fast_slab)
    var r2 = ch.try_recv_slab(stats_slab)
    assert_equal(r1.or_else(SendInt(0)).value, 10)
    assert_equal(r2.or_else(SendInt(0)).value, 20)
    _ = ch^
    _ = fast_slab.reclaim_remote_frees()
    _ = stats_slab.reclaim_remote_frees()
    assert_equal(stats_slab.local_frees(), 2)


def _run_layer0_algebra[P: Proactor](mut rt: Runtime[P]) raises -> Int:
    var dl = OwnedDLHandle()
    var thread_spy = dl.check_symbol(
        "perno_alloc_spy_thread_count"
    ) and dl.check_symbol("perno_alloc_spy_thread_reset")
    var spy_active = thread_spy or (
        dl.check_symbol("perno_alloc_spy_count")
        and dl.check_symbol("perno_alloc_spy_reset")
    )
    var require_spy = getenv("PERNO_REQUIRE_ALLOC_SPY", "") == "1"
    if require_spy:
        assert_true(spy_active, "alloc_spy required for Layer-0 algebra check")

    var shard = CoreShard[P]()
    var stop_src = StopSource()

    var backing: Array[UInt8, 4] = [0xAA, 0xBB, 0xCC, 0xDD]
    var raw = Pointer(to=backing[0]).unsafe_origin_cast[MutUntrackedOrigin]()
    var rec = _ConsumerRecycler()
    var rec_ptr = Pointer(to=rec).unsafe_origin_cast[MutUntrackedOrigin]()

    def _consume_flat_leases(
        var tup: Tuple[BufLease, Int, BufLease]
    ) {imm rec_ptr} -> Int:
        var total = 0
        var total_ptr = Pointer(to=total).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        def _elt[idx: Int](var elt: tup.Ts[idx]) {imm rec_ptr, imm total_ptr}:
            comptime if idx == 0:
                var ls = rebind_var[BufLease](elt^)
                total_ptr[] += ls.len
                ls^.release(rec_ptr[])
            elif idx == 1:
                total_ptr[] += rebind_var[Int](elt^)
            else:
                var ls = rebind_var[BufLease](elt^)
                total_ptr[] += ls.len
                ls^.release(rec_ptr[])

        tup^.consume_elements(_elt)
        return total

    def _consume_grouped_leases(
        var tup: Tuple[Tuple[BufLease, Int], BufLease]
    ) {imm rec_ptr} -> Int:
        var total = 0
        var total_ptr = Pointer(to=total).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        def _outer[idx: Int](var elt: tup.Ts[idx]) {imm rec_ptr, imm total_ptr}:
            comptime if idx == 0:
                var inner = rebind_var[Tuple[BufLease, Int]](elt^)

                def _inner[
                    j: Int
                ](var ie: inner.Ts[j]) {imm rec_ptr, imm total_ptr}:
                    comptime if j == 0:
                        var ls = rebind_var[BufLease](ie^)
                        total_ptr[] += ls.len
                        ls^.release(rec_ptr[])
                    else:
                        total_ptr[] += rebind_var[Int](ie^)

                inner^.consume_elements(_inner)
            else:
                var ls = rebind_var[BufLease](elt^)
                total_ptr[] += ls.len
                ls^.release(rec_ptr[])

        tup^.consume_elements(_outer)
        return total

    # Warm once before arming alloc_spy.
    var w = shard.block_on(
        Just[Int](10) & Just[Int](20) & Just[Int](12)
        | then(_sum3)
        | let_value(_mul2_sender)
        | with_stop_token(stop_src.token())
    )
    assert_equal(w, 84)

    if spy_active:
        if thread_spy:
            dl.get_function[NoneType]("perno_alloc_spy_thread_reset")()
        else:
            dl.get_function[NoneType]("perno_alloc_spy_reset")()

    for _ in range(128):
        # Flat `&` + `|` + `let_value` + `with_stop_token`.
        var r_flat = shard.block_on(
            Just[Int](10) & Just[Int](20) & Just[Int](12)
            | then(_sum3)
            | let_value(_mul2_sender)
            | with_stop_token(stop_src.token())
        )
        assert_equal(r_flat, 84)

        # Explicit `group(...)` nested tuple `(Tuple[Int, Int], Int)`.
        var r_grp = shard.block_on(
            group(Just[Int](10) & Just[Int](20)) & Just[Int](12)
            | then(_sum_grouped)
        )
        assert_equal(r_grp, 42)

        # Linear `BufLease` flowing through `pipe`, `|`, `let_value`, flat `&`, and `group`.
        var l1 = BufLease(UInt16(1), UInt16(11), raw, 32, UInt32(0))
        var l2 = BufLease(UInt16(1), UInt16(12), raw, 48, UInt32(0))
        var r_lin_flat = shard.block_on(
            (
                pipe(Just(l1^))
                | then(_pass_lease)
                | let_value(_forward_lease_sender)
            )
            & Just[Int](8)
            & Just(l2^)
            | then(_consume_flat_leases)
        )
        assert_equal(r_lin_flat, 88)

        var l3 = BufLease(UInt16(1), UInt16(13), raw, 16, UInt32(0))
        var l4 = BufLease(UInt16(1), UInt16(14), raw, 24, UInt32(0))
        var r_lin_grp = shard.block_on(
            group(Just(l3^) & Just[Int](5)) & Just(l4^)
            | then(_consume_grouped_leases)
        )
        assert_equal(r_lin_grp, 45)

    if spy_active:
        var allocs = dl.get_function[UInt64](
            "perno_alloc_spy_thread_count"
        )() if thread_spy else dl.get_function[UInt64](
            "perno_alloc_spy_count"
        )()
        if allocs != UInt64(0) and dl.check_symbol(
            "perno_alloc_spy_dump_recent"
        ):
            dl.get_function[NoneType]("perno_alloc_spy_dump_recent")()
        assert_equal(
            allocs,
            UInt64(0),
            String(
                t"Layer-0 algebra + BufLease via .mojoc allocated {allocs}!"
            ),
        )

    assert_true(not stop_src.stop_requested())
    assert_equal(rec.count, 128 * 4)
    assert_equal(rec.sum_bids, 128 * (11 + 12 + 13 + 14))
    _ = backing[0]
    return rec.count


def test_mojoc_layer0_algebra_and_linear_buflease() raises:
    """Verify Layer-0 `|`/`&`/`group` operator algebra + linear `BufLease` via `.mojoc` with `alloc_spy == 0` under `with_default_runtime`.
    """
    assert_equal(
        with_default_runtime[Int, _run_layer0_algebra](
            RuntimeConfig(num_p_shards=1, enable_heartbeat=False)
        ),
        128 * 4,
    )


def test_mojoc_optin_resilience_sim_dst_and_layer0() raises:
    """Verify opt-in `perno.resilience` (`retry`/`fallback`/`recover`/`timeout`/`hedged_race`) under `SimProactor` virtual time and Layer-0 `alloc_spy == 0` via `.mojoc`.
    """
    # 1. Layer-1 resilience helpers under deterministic SimProactor virtual time.
    var sim_shard = CoreShard[SimProactor](shard_id=UInt16(3))

    def _dst_resilience(mut io: FiberIo[SimProactor]) raises -> Int:
        # 1a. Exponential backoff retry: fails twice, succeeds on 3rd attempt (+30ms virtual).
        var tries = 0

        def _flaky(
            mut cio: FiberIo[SimProactor],
        ) raises IoError {mut tries} -> Int:
            tries += 1
            if tries < 3:
                raise IoError.AGAIN
            return 10

        var r_retry = retry(
            io,
            RetryPolicy.exponential(4, Duration.ms(10), 2.0, Duration.ms(100)),
            _flaky,
        )
        assert_equal(r_retry, 10)
        assert_equal(tries, 3)

        # 1b. Fallback recovers error, but NEVER masks IoError.STOPPED.
        def _fail_io(mut cio: FiberIo[SimProactor]) raises IoError -> Int:
            raise IoError.CONNREFUSED

        def _backup_ok(mut cio: FiberIo[SimProactor]) raises IoError -> Int:
            return 20

        var r_fb = fallback(io, _fail_io, _backup_ok)
        assert_equal(r_fb, 20)

        def _fail_stopped(mut cio: FiberIo[SimProactor]) raises IoError -> Int:
            raise IoError.STOPPED

        var saw_stopped = False
        try:
            _ = fallback(io, _fail_stopped, _backup_ok)
        except err:
            saw_stopped = err == IoError.STOPPED
        assert_true(saw_stopped)

        # 1c. Recover maps IoError to value.
        var r_rec = recover(io, _fail_io, _recover_20)
        assert_equal(r_rec, 20)

        # 1d. Timeout cancels 10s sleep in 20ms virtual time.
        def _hang_10s(
            mut cio: FiberIo[SimProactor], tok: StopToken
        ) raises IoError -> Int:
            sleep_stoppable(cio, Duration.secs(10), tok)
            return 0

        var saw_timeout = False
        try:
            _ = timeout(io, Duration.ms(20), _hang_10s)
        except err:
            saw_timeout = err == IoError.TIMED_OUT
        assert_true(saw_timeout)

        # 1e. Immediate `race` and `hedged_race`: 10s primary vs 5ms backup -> backup wins, cancels 10s primary!
        def _fast_backup(
            mut cio: FiberIo[SimProactor], tok: StopToken
        ) raises IoError -> Int:
            sleep_stoppable(cio, Duration.ms(5), tok)
            return 202

        var r_imm_race = race(io, _hang_10s, _fast_backup)
        assert_equal(r_imm_race, 202)
        var r_race = hedged_race(io, _hang_10s, _fast_backup, Duration.ms(10))
        assert_equal(r_race, 202)
        return r_retry + r_fb + r_rec + r_imm_race + r_race

    var dst_total = run_fiber(sim_shard, _dst_resilience)
    assert_equal(dst_total, 454)
    var vnow = sim_shard.proactor_ref().virtual_now_ns
    assert_true(vnow >= Duration.ms(65).as_ns())
    assert_true(vnow < Duration.secs(1).as_ns())
    assert_true(sim_shard.proactor_ref().verify_zero_leaks())

    # 2. Layer-0 resilience senders composed with `|` / `&` under `SimProactor` with `alloc_spy == 0`.
    var dl = OwnedDLHandle()
    var thread_spy = dl.check_symbol(
        "perno_alloc_spy_thread_count"
    ) and dl.check_symbol("perno_alloc_spy_thread_reset")
    var spy_active = thread_spy or (
        dl.check_symbol("perno_alloc_spy_count")
        and dl.check_symbol("perno_alloc_spy_reset")
    )
    var require_spy = getenv("PERNO_REQUIRE_ALLOC_SPY", "") == "1"
    if require_spy:
        assert_true(spy_active, "alloc_spy required for resilience L0 check")

    var l0_sim = CoreShard[SimProactor](shard_id=UInt16(4))
    # Warm once before arming alloc_spy.
    var w = l0_sim.block_on(
        (
            (JustError[IoError, Int](IoError.IO) | fallback_to(Just[Int](10)))
            & (
                JustError[IoError, Int](IoError.AGAIN)
                | recover_with(_recover_20)
            )
            & (Just[Int](12) | delay_by(Duration.ms(1)))
        )
        | then(_sum3)
    )
    assert_equal(w, 42)

    if spy_active:
        if thread_spy:
            dl.get_function[NoneType]("perno_alloc_spy_thread_reset")()
        else:
            dl.get_function[NoneType]("perno_alloc_spy_reset")()

    for _ in range(64):
        var r_fan = l0_sim.block_on(
            (
                (
                    JustError[IoError, Int](IoError.IO)
                    | fallback_to(Just[Int](10))
                )
                & (
                    JustError[IoError, Int](IoError.AGAIN)
                    | recover_with(_recover_20)
                )
                & (Just[Int](12) | delay_by(Duration.ms(1)))
            )
            | then(_sum3)
        )
        assert_equal(r_fan, 42)

        var r_hedge = l0_sim.block_on(
            SleepSender(Duration.secs(10))
            | then(_tag_101)
            | hedged_with(
                SleepSender(Duration.ms(1)) | then(_tag_202), Duration.ms(2)
            )
            | timeout_after(Duration.secs(1))
        )
        assert_equal(r_hedge, 202)

    if spy_active:
        var allocs = dl.get_function[UInt64](
            "perno_alloc_spy_thread_count"
        )() if thread_spy else dl.get_function[UInt64](
            "perno_alloc_spy_count"
        )()
        if allocs != UInt64(0) and dl.check_symbol(
            "perno_alloc_spy_dump_recent"
        ):
            dl.get_function[NoneType]("perno_alloc_spy_dump_recent")()
        assert_equal(
            allocs,
            UInt64(0),
            String(t"perno.resilience Layer-0 via .mojoc allocated {allocs}!"),
        )
    assert_true(l0_sim.proactor_ref().verify_zero_leaks())


def test_mojoc_wave3_run_sim_run_and_three_tier_exports() raises:
    """Verifies Gap 11.8/13.8 `perno.run`, `perno.sim_run`, `perno.spi`, `perno.experimental`, and `perno._compat` via `.mojoc`.
    """
    assert_equal(String(PERNO_VERSION), "0.2.0")
    assert_true(TESTED_MOJO_MIN_VERSION.byte_length() > 0)
    assert_equal(SpiIoBufferDomain.GPU_PINNED.raw_value(), UInt8(3))
    assert_equal(ExpUringTier.TIER3_5_15, ExpUringTier.TIER3_5_15)
    var h = SpiTickPollHook()
    assert_true(not Bool(h.pending_poll_deadline_ns()))
    var noop_shard = CoreShard[SpiNoopProactor](shard_id=UInt16(5))
    _ = noop_shard

    def _sim_fn(mut io: FiberIo[SimProactor]) raises -> Int:
        io.sleep(Duration.ms(10))
        return 77

    var sres = sim_run(_sim_fn, seed=UInt64(777))
    assert_equal(sres.value, 77)
    assert_equal(sres.open_fds, 0)
    assert_true(sres.zero_leaks)

    def _live_fn(mut io: FiberIo[DefaultProactor]) raises -> Int:
        io.sleep(Duration.us(50))
        return 55

    assert_equal(run(_live_fn, config=RuntimeConfig(num_p_shards=1)), 55)

    # Verify Wave-1 Tier-1/Tier-2/bytes additions via `perno.mojoc`.
    var rc = LocalRc[Int](42)
    var rc2 = rc.copy()
    assert_equal(rc.strong_count(), 2)
    assert_equal(rc2.get(), 42)
    var lk = SpinLock()
    assert_true(lk.try_lock())
    lk.unlock()
    var bm = BytesMut(capacity=64)
    bm.write("GET / HTTP/1.1\r\n\r\n")
    var frozen = bm^.freeze()
    assert_equal(find_crlf_crlf(frozen.as_span()), 14)
    assert_true(validate_utf8(frozen.as_span()))
    assert_true(SockAddr.is_ip_literal("127.0.0.1"))
    assert_true(SockAddr.is_ip_literal("[::1]"))
    var rbuf = List[UInt8](length=16, fill=UInt8(0))
    fill_random(Span(rbuf))

    def _any_io_sim(mut io: FiberIo[SimProactor]) raises -> Int:
        var any = AnyIo.from_io(io)
        var tg = TimeoutStopGuard()
        assert_true(tg.arm(any.worker(), Duration.ms(50), StopToken()))
        any.io_sleep_with(Duration.ms(5), tg.token())
        tg.disarm(any.worker())
        assert_true(not tg.was_timed_out())
        return 19

    var any_res = sim_run(_any_io_sim, seed=UInt64(999))
    assert_equal(any_res.value, 19)
    assert_true(any_res.zero_leaks)

    # Verify v0.2.0 Tier-2/resilience/introspect exports via `perno.mojoc`.
    var gcra = GcraRateLimiter.from_interval(Duration.ms(10), burst=2)
    var dec = gcra.check(UInt64(1_000_000_000))
    assert_true(dec.allowed)
    assert_equal(dec.remaining, 1)
    var tb = TokenBucket(10.0, 2.0)
    assert_true(tb.check(UInt64(1_000_000_000)).allowed)
    var cidr = CidrRange.parse("10.0.0.0/8")
    assert_true(cidr.contains(SockAddr.parse("[::ffff:10.1.2.3]:443")))
    var k1 = Array[UInt8, 8](fill=UInt8(7))
    var k2 = Array[UInt8, 8](fill=UInt8(7))
    assert_true(constant_time_eq(Span(k1), Span(k2)))
    secure_zero(Span(k1))
    assert_equal(Int(k1[0]), 0)
    var hist = HdrLatencyHistogram()
    hist.record_ns(UInt64(42))
    assert_equal(hist.sum_ns(), UInt64(42))
    assert_equal(hist.count_le_ns(UInt64(42)), UInt64(1))
    assert_true(Int(O_EXCL) != 0 and Int(AT_REMOVEDIR) != 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
