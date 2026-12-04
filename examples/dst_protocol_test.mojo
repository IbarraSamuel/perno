"""Deterministic Simulation Testing (DST) for a single generic protocol.

Demonstrates:
- ONE unmodified `def run_protocol[I: Io](mut io: I, ...)` generic over `Io`
- Live execution on `DefaultProactor` (native `kqueue` / `io_uring` / IOCP)
- Fault-injected execution on `SimProactor` (`ProactorConfig(seed=..., sim_faults=...)`)
  running 20 seeds x 5 simulated seconds = 100 simulated seconds in milliseconds
  under 60% short-I/O and 30% completion reordering with zero virtual leaks
"""

from std.testing import assert_equal, assert_true

from perno import (
    CalibratedClock,
    CoreShard,
    Duration,
    FiberExecutor,
    FiberIo,
    File,
    Io,
    IoGroup,
    ProactorConfig,
    SimFaultConfig,
    SimProactor,
    SockAddr,
    TcpListener,
    TcpStream,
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
            with listener[].accept(sio).closing(sio) as conn:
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
        var cfg = ProactorConfig(
            seed=UInt64(7000 + seed_idx), sim_faults=faults
        )
        var sim_shard = CoreShard[SimProactor](shard_id=UInt16(0), config=cfg)
        var sim_exec = FiberExecutor(sim_shard)

        def _run_sim(mut io: FiberIo[SimProactor]) raises -> Int:
            return run_protocol(
                io, Duration.secs(5), String("/sim/state.bin"), use_file=True
            )

        sim_total += sim_exec.run_fiber(_run_sim)
        assert_true(
            sim_shard.proactor_ref().virtual_now_ns >= Duration.secs(5).as_ns()
        )
        assert_true(sim_shard.proactor_ref().verify_zero_leaks())

    var wall_ms = Float64(clock.now_ns() - t0) / 1_000_000.0
    assert_equal(sim_total, 20 * 19)
    assert_true(
        wall_ms < 500.0,
        String(t"100 simulated seconds took {wall_ms} ms real wall time"),
    )
    print(
        "dst_protocol_test OK: live_echoed=",
        live_echoed,
        "sim_total=",
        sim_total,
        "wall_ms=",
        wall_ms,
    )
