"""Multi-client async TCP echo server using Perno Layer-1 Fibers.

Demonstrates:
- `with Runtime(RuntimeConfig(...)) as rt:` automatic startup/shutdown
- `FiberExecutor` on a single `CoreShard` and `Runtime.run_fiber`
- Linear `ClosingListener` / `ClosingStream` guards (`.closing(io)`)
- `IoGroup.for_io(io)` + `spawn(io, arg^, handler)` moving non-`Copyable` `TcpStream`
- Zero-copy `RecvStream.next_scoped(io)` + `SockAddr.localhost(0)`
- Graceful accept-loop shutdown via `StopSource` + `accept_stoppable`
"""

from std.testing import assert_equal

from perno import (
    CoreShard,
    DefaultProactor,
    FiberExecutor,
    FiberIo,
    IoError,
    IoGroup,
    Runtime,
    RuntimeConfig,
    SockAddr,
    StopSource,
    StopToken,
    TcpListener,
    TcpStream,
)


def _run_multi_client_echo(mut io: FiberIo[]) raises -> Int:
    with TcpListener.bind(io, SockAddr.localhost(0)).closing(io) as listener:
        var addr = listener[].local_addr()
        var stop_src = StopSource()
        var srv_grp = IoGroup.for_io(io)
        var total_echoed = 0

        def _accept_loop(
            mut sio: FiberIo[], var tok: StopToken
        ) raises {var listener, mut total_echoed}:
            var conn_grp = IoGroup.for_io(sio)
            while True:
                var stream: TcpStream[DefaultProactor.Fd]
                try:
                    stream = listener[].accept_stoppable(sio, tok)
                except err:
                    if err == IoError.STOPPED or err == IoError.CANCELED:
                        break
                    raise err

                def _handle_client(
                    mut cio: FiberIo[],
                    var conn: TcpStream[DefaultProactor.Fd],
                ) raises {mut total_echoed}:
                    with conn^.closing(cio) as c:
                        var rstream = c[].recv_stream()
                        while case .some(var chunk) = rstream.next_scoped(cio):
                            with chunk^ as data:
                                total_echoed += c[].send_all(cio, data)

                # Moves non-Copyable `TcpStream` directly into the child fiber.
                conn_grp.spawn(sio, stream^, _handle_client)
            conn_grp^.wait_all_raising(sio)

        srv_grp.spawn(io, stop_src.token(), _accept_loop)

        # Spawn 4 concurrent clients, moving loop index `idx` by value (zero aliasing).
        var cli_grp = IoGroup.for_io(io)
        for idx in range(4):

            def _client(mut cio: FiberIo[], var cid: Int) raises {imm addr}:
                with TcpStream.connect(cio, addr).closing(cio) as client:
                    var req = String(t"echo-client-{cid}")
                    _ = client[].send_all(cio, req)
                    var reply = List[UInt8](
                        length=req.byte_length(), fill=UInt8(0)
                    )
                    client[].recv_exact(cio, Span(reply))
                    assert_equal(StringSpan(unsafe_from_utf8=Span(reply)), req)

            cli_grp.spawn(io, idx, _client)

        cli_grp^.wait_all_raising(io)
        _ = stop_src.request_stop(io.worker())
        srv_grp^.wait_all_raising(io)
        return total_echoed


def main() raises:
    # 1. Multi-shard `with Runtime(...) as rt:` automatic start/shutdown
    var runtime_echoed: Int
    with Runtime(RuntimeConfig(num_p_shards=2)) as rt:
        runtime_echoed = rt[].run_fiber(_run_multi_client_echo)
    assert_equal(runtime_echoed, 4 * 13)

    # 2. Direct single-shard `CoreShard` + `FiberExecutor`
    var shard = CoreShard()
    var exec = FiberExecutor(shard)
    var local_echoed = exec.run_fiber(_run_multi_client_echo)
    assert_equal(local_echoed, 4 * 13)

    print(
        "tcp_echo OK: runtime_echoed=",
        runtime_echoed,
        "local_echoed=",
        local_echoed,
    )
