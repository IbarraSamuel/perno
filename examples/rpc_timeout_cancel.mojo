"""Client/server RPC with `Duration`, `read_with`, `TimeoutStopGuard`, `WithStopToken`, and `accept_resilient`.

Demonstrates:
- Zero-cost `Duration.ms(...)` / `Duration.secs(...)`
- Cooperative `Io.sleep(Duration)`
- Unified `TcpStream.read_with(io, buf, Optional(Duration), tok)` timing out slow RPCs
- Stack-pinned `TimeoutStopGuard` chaining an outer `StopToken` with a per-call deadline
- `WithStopToken(SleepSender(...), tok)` canceling a 10-second timer in milliseconds
- Resilient server accept loop (`TcpListener.accept_resilient`) with `StopSource` shutdown
  and zero-leak `IoGroup.reap_completed`
"""

from std.testing import assert_equal, assert_true

from perno import (
    Duration,
    FiberIo,
    IoError,
    IoGroup,
    SockAddr,
    StopSource,
    StopToken,
    TcpListener,
    TcpStream,
    TimeoutStopGuard,
)
from perno.spi import (
    CalibratedClock,
    CoreShard,
    FiberExecutor,
    SleepSender,
    WithStopToken,
)


def _rpc_demo(mut io: FiberIo[]) raises -> Tuple[Int, Bool, Bool]:
    with TcpListener.bind(io, SockAddr.localhost(0)).closing(io) as listener:
        var addr = listener[].local_addr()
        var stop_src = StopSource()
        var srv_grp = IoGroup.for_io(io)

        def _rpc_server(
            mut sio: FiberIo[], var tok: StopToken
        ) raises {var listener}:
            var conn_grp = IoGroup.for_io(sio)
            while True:
                var stream: TcpStream
                try:
                    stream = listener[].accept_resilient(sio, tok)
                except err:
                    if err == IoError.STOPPED or err == IoError.CANCELED:
                        break
                    raise err

                def _serve_rpc(
                    mut cio: FiberIo[],
                    var conn: TcpStream,
                ) raises:
                    with conn^.closing(cio) as c:
                        var req = List[UInt8](length=4, fill=UInt8(0))
                        try:
                            c[].recv_exact(cio, Span(req))
                        except:
                            return
                        var cmd = StringSpan(unsafe_from_utf8=Span(req))
                        if cmd == "slow":
                            cio.sleep(Duration.ms(120))
                        try:
                            _ = c[].send_all(cio, "PONG")
                        except:
                            pass

                conn_grp.spawn(sio, stream^, _serve_rpc)
                _ = conn_grp.reap_completed(sio.worker())
            conn_grp^.wait_all_raising(sio)

        srv_grp.spawn(io, stop_src.token(), _rpc_server)

        # 1. Fast RPC succeeds well before the 500ms deadline using `read_with`.
        var fast_bytes: Int
        with TcpStream.connect(io, addr).closing(io) as cli_fast:
            _ = cli_fast[].send_all(io, "fast")
            var reply = List[UInt8](length=4, fill=UInt8(0))
            fast_bytes = cli_fast[].read_with(
                io, Span(reply), Optional(Duration.ms(500)), stop_src.token()
            )
            assert_equal(StringSpan(unsafe_from_utf8=Span(reply)), "PONG")

        # 2. Slow RPC exceeds the 15ms deadline via stack-pinned `TimeoutStopGuard`
        #    and `read_with`, distinguishing deadline expiry (`TIMED_OUT`) from stop.
        var saw_timeout = False
        with TcpStream.connect(io, addr).closing(io) as cli_slow:
            _ = cli_slow[].send_all(io, "slow")
            var reply = List[UInt8](length=4, fill=UInt8(0))
            var tmo_guard = TimeoutStopGuard()
            if tmo_guard.arm(io.worker(), Duration.ms(15), stop_src.token()):
                try:
                    _ = cli_slow[].read_with(
                        io, Span(reply), None, tmo_guard.token()
                    )
                except err:
                    saw_timeout = tmo_guard.was_timed_out() or (
                        err == IoError.TIMED_OUT
                    )
            tmo_guard.disarm(io.worker())

        # 3. `WithStopToken` cancels a 10-second `SleepSender` and stops the accept loop.
        var sleep_stopped = False
        var cancel_grp = IoGroup.for_io(io)

        def _long_waiter(
            mut wio: FiberIo[], var tok: StopToken
        ) raises {mut sleep_stopped}:
            try:
                _ = wio.async_op(
                    WithStopToken(SleepSender(Duration.secs(10)), tok)
                )
            except err:
                sleep_stopped = err == IoError.STOPPED

        cancel_grp.spawn(io, stop_src.token(), _long_waiter)
        io.sleep(Duration.ms(5))
        _ = stop_src.request_stop(io.worker())
        cancel_grp^.wait_all_raising(io)
        srv_grp^.wait_all_raising(io)
        return (fast_bytes, saw_timeout, sleep_stopped)


def main() raises:
    var clock = CalibratedClock()
    var t0 = clock.now_ns()

    var shard = CoreShard()
    var exec = FiberExecutor(shard)
    var res = exec.run_fiber(_rpc_demo)

    var elapsed_ms = Float64(clock.now_ns() - t0) / 1_000_000.0
    assert_equal(res[0], 4)
    assert_true(res[1], "expected slow RPC to time out")
    assert_true(res[2], "expected WithStopToken to cancel 10s sleep")
    assert_true(
        elapsed_ms < 2000.0,
        String(t"expected prompt cancellation, took {elapsed_ms} ms"),
    )
    print(
        "rpc_timeout_cancel OK: fast_bytes=",
        res[0],
        "timed_out=",
        res[1],
        "canceled=",
        res[2],
    )
