"""Deterministic Simulation Testing (DST) for a single generic protocol.

Demonstrates:
- ONE unmodified `def run_protocol[I: Io](mut io: I, ...)` generic over `Io`
- Live execution on `DefaultProactor` (native `kqueue` / `io_uring`)
- Fault-injected execution via `perno.sim_run(...)` (`SimProactor` + `SimFaultConfig`)
  running 20 seeds x 5 simulated seconds = 100 simulated seconds in milliseconds
  under 60% short-I/O and 30% completion reordering with automatic strict
  invariant verification (zero buffer leaks, zero pending ops, zero leaked FDs)
- v0.2.0 foundation primitives under DST: zero-alloc `CidrRange` (with default
  `::ffff:` IPv4-mapped unmapping), `GcraRateLimiter.check` / `TokenBucket.check`
  returning `RateLimitDecision` over `io.io_now_ns()`, `File.create_unique_at` &
  linear `ClosingTempFile`, `constant_time_eq`/`secure_zero`,
  `HdrLatencyHistogram.{sum_ns,count_le_ns}`, and `io.io_shard_id()`
"""

from std.collections import Array
from std.testing import assert_equal, assert_false, assert_true

from perno import (
    Duration,
    FiberIo,
    File,
    IoError,
    IoGroup,
    SockAddr,
    TcpListener,
    TcpStream,
    sim_run,
)
from perno.introspect import HdrLatencyHistogram
from perno.resilience import (
    GcraRateLimiter,
    RateLimitDecision,
    TokenBucket,
)
from perno.spi import (
    CalibratedClock,
    CidrRange,
    ClosingTempFile,
    CoreShard,
    FiberExecutor,
    Io,
    SimFaultConfig,
    SimProactor,
    constant_time_eq,
    create_dir,
    remove_file_at,
    secure_zero,
)


def run_protocol[
    I: Io
](mut io: I, delay: Duration, vpath: String, use_file: Bool) raises -> Int:
    """Single generic client/server + file protocol tested live AND under DST.
    """
    var echoed = 0
    with TcpListener.bind(io, SockAddr.localhost(0)).closing(io) as listener:
        var addr = listener[].local_addr()
        var grp = IoGroup.for_io(io)

        def _server(mut sio: I) raises {var listener, mut echoed}:
            with listener[].accept_resilient(sio).closing(sio) as conn:
                var rx = List[UInt8](length=19, fill=UInt8(0))
                conn[].recv_exact(sio, Span(rx))
                echoed = conn[].send_all(sio, Span(rx))

        def _client(mut cio: I) raises {imm addr, imm delay}:
            cio.yield_now()
            with TcpStream.connect(cio, addr).closing(cio) as cli:
                cio.sleep(delay)
                var req: StringSpan = "PERNO-DST-VERIFIED!"
                _ = cli[].send_all(cio, req)
                var reply = List[UInt8](length=19, fill=UInt8(0))
                cli[].recv_exact(cio, Span(reply))
                assert_equal(StringSpan(unsafe_from_utf8=Span(reply)), req)

        grp.spawn(io, _server)
        grp.spawn(io, _client)
        grp^.wait_all_raising(io)

    if use_file:
        with File.create(io, vpath).closing(io) as f:
            var nw = f[].write_all_at(io, 0, "dst-checkpoint")
            assert_equal(nw, 14)
            f[].sync_all(io, full_sync=False)
        with File.open_read(io, vpath).closing(io) as f_ro:
            var buf = List[UInt8](length=14, fill=UInt8(0))
            f_ro[].read_exact_at(io, 0, Span(buf))
            assert_equal(
                StringSpan(unsafe_from_utf8=Span(buf)), "dst-checkpoint"
            )

    return echoed


def main() raises:
    # 1. Execute `run_protocol` live on `DefaultProactor`
    var live_shard = CoreShard()
    var live_exec = FiberExecutor(live_shard)

    def _run_live(mut io: FiberIo[]) raises -> Int:
        return run_protocol(io, Duration.ms(1), String(""), use_file=False)

    var live_echoed = live_exec.run_fiber(_run_live)
    assert_equal(live_echoed, 19)

    # 2. Execute the EXACT SAME `run_protocol` across 20 fault-injected `SimProactor` seeds
    #    (20 x 5s = 100 simulated seconds of virtual time, 60% short-I/O, 30% reorder)
    var faults = SimFaultConfig(
        short_io_pct=UInt8(60),
        reorder_pct=UInt8(30),
        min_delay_ns=UInt64(500),
        max_delay_ns=UInt64(5_000),
    )
    var clock = CalibratedClock()
    var t0 = clock.now_ns()
    var sim_total = 0

    for seed_idx in range(20):

        def _run_sim(mut io: FiberIo[SimProactor]) raises -> Int:
            return run_protocol(
                io, Duration.secs(5), String("/sim/state.bin"), use_file=True
            )

        var sim_res = sim_run(
            _run_sim,
            seed=UInt64(7000 + seed_idx),
            faults=faults,
        )
        sim_total += sim_res.value
        assert_true(sim_res.virtual_now_ns >= Duration.secs(5).as_ns())
        assert_true(sim_res.zero_leaks)
        assert_equal(sim_res.open_fds, 0)

    var wall_ms = Float64(clock.now_ns() - t0) / 1_000_000.0
    assert_equal(sim_total, 20 * 19)
    assert_true(
        wall_ms < 500.0,
        String(t"100 simulated seconds took {wall_ms} ms real wall time"),
    )

    # 3. Deterministic v0.2.0 foundation showcase (`CidrRange`, `RateLimitDecision`,
    #    `ClosingTempFile`, `constant_time_eq`/`secure_zero`, `HdrLatencyHistogram`,
    #    and `io.io_shard_id()`) under `sim_run(..., strict_fds=True)`.
    def _v02_dst_showcase(mut io: FiberIo[SimProactor]) raises -> Int:
        assert_equal(io.io_shard_id(), 0)

        var trusted = CidrRange.parse("127.0.0.0/8")
        var peer = SockAddr.parse("[::ffff:127.0.0.1]:8443")
        assert_true(peer.is_loopback())
        assert_true(trusted.contains(peer))
        assert_false(trusted.contains(peer, unmap_v4_mapped=False))

        var gcra = GcraRateLimiter.from_interval(Duration.ms(10), burst=2)
        var t_start = io.io_now_ns()
        var d1: RateLimitDecision = gcra.check(t_start)
        var d2 = gcra.check(t_start)
        var d3 = gcra.check(t_start)
        assert_true(d1.allowed and d2.allowed and not d3.allowed)
        assert_equal(d3.remaining, 0)
        assert_true(d3.retry_after_ns > UInt64(0))
        assert_equal(gcra.remaining(t_start + Duration.ms(20).as_ns()), 2)

        var tb = TokenBucket(100.0, 2.0, start_ns=t_start)
        assert_true(tb.check(t_start).allowed)

        var secret = Array[UInt8, 16](fill=UInt8(0xA5))
        var expected = Array[UInt8, 16](fill=UInt8(0xA5))
        assert_true(constant_time_eq(Span(secret), Span(expected)))
        secure_zero(Span(secret))
        assert_equal(Int(secret[0]), 0)

        var hist = HdrLatencyHistogram()
        hist.record_ns(UInt64(250))
        hist.record_ns(UInt64(1_000))
        assert_equal(hist.sum_ns(), UInt64(1_250))
        assert_equal(hist.count_le_ns(UInt64(1_000)), UInt64(2))

        create_dir(io, "/spool", 0o700)
        with File.open_dir(io, "/spool").closing(io) as dir_f:
            var f, rel = File.create_unique_at(io, dir_f.fd(), "upload_")
            _ = f.write_all_at(io, 0, "payload")
            f^.close(io)
            remove_file_at(io, dir_f.fd(), rel)
            with ClosingTempFile.create_at(io, dir_f.fd(), "scoped_") as tmp:
                _ = tmp.write_all_at(io, 0, "ephemeral")
        return 1

    var v02_res = sim_run(_v02_dst_showcase, seed=UInt64(2026), strict_fds=True)
    assert_equal(v02_res.value, 1)
    assert_true(v02_res.zero_leaks)
    assert_equal(v02_res.open_fds, 0)

    print(
        "dst_protocol_test OK: live_echoed=",
        live_echoed,
        "sim_total=",
        sim_total,
        "wall_ms=",
        wall_ms,
    )
