"""Multi-client async TCP echo server using Perno Layer-1 Fibers.

Demonstrates:
- `with Runtime(RuntimeConfig(num_p_shards=2)) as rt:` + `rt[].start_serving_all_shards(...)`
  (Linux `SO_REUSEPORT` per-shard listeners / macOS multi-shard FD handoff + `accept_resilient`)
- Zero-leak `IoGroup` completed-task reaping (`reap_completed`)
- Linear `ClosingListener` / `ClosingStream` guards (`.closing(io)`)
- Zero-copy `RecvStream.next_scoped(io)` + `SockAddr.localhost(0)`
- Two-phase graceful shutdown via `MultiShardStopSource` & `rt[].drain(...)`
"""

from std.atomic import Atomic, Ordering
from std.memory import Pointer
from std.testing import assert_equal, assert_true

from perno import (
    CoreShard,
    DefaultProactor,
    Duration,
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


def _run_single_shard_echo(mut io: FiberIo[]) raises -> Int:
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
                    stream = listener[].accept_resilient(sio, tok)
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
                _ = conn_grp.reap_completed(sio.worker())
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
    # 1. Multi-shard `serve_all_shards` across 2 P-core shards
    var total_echoed = Atomic[Int](0)
    var shard0_conns = Atomic[Int](0)
    var shard1_conns = Atomic[Int](0)
    var echoed_ptr = Pointer(to=total_echoed).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var s0_ptr = Pointer(to=shard0_conns).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var s1_ptr = Pointer(to=shard1_conns).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    with Runtime(RuntimeConfig(num_p_shards=2)) as rt:

        def _handle_conn(
            mut cio: FiberIo[],
            var conn: TcpStream[DefaultProactor.Fd],
            shard_idx: Int,
            tok: StopToken,
        ) raises {imm echoed_ptr, imm s0_ptr, imm s1_ptr}:
            if shard_idx == 0:
                _ = s0_ptr[].fetch_add[ordering=Ordering.relaxed](1)
            else:
                _ = s1_ptr[].fetch_add[ordering=Ordering.relaxed](1)
            with conn^.closing(cio) as c:
                var rstream = c[].recv_stream()
                while case .some(var chunk) = rstream.next_scoped(cio):
                    with chunk^ as data:
                        var n = c[].send_all(cio, data)
                        _ = echoed_ptr[].fetch_add[ordering=Ordering.relaxed](n)

        var srv = rt[].start_serving_all_shards(
            SockAddr.localhost(0), _handle_conn
        )
        var addr = srv.local_addr()

        # Drive 6 concurrent clients from a client FiberExecutor
        var cli_shard = CoreShard()
        var cli_exec = FiberExecutor(cli_shard)

        def _run_clients(mut io: FiberIo[]) raises {imm addr}:
            var cli_grp = IoGroup.for_io(io)
            for idx in range(6):

                def _client(mut cio: FiberIo[], var cid: Int) raises {imm addr}:
                    with TcpStream.connect(cio, addr).closing(cio) as client:
                        var req = String(t"echo-client-{cid}")
                        _ = client[].send_all(cio, req)
                        var reply = List[UInt8](
                            length=req.byte_length(), fill=UInt8(0)
                        )
                        client[].recv_exact(cio, Span(reply))
                        assert_equal(
                            StringSpan(unsafe_from_utf8=Span(reply)), req
                        )

                cli_grp.spawn(io, idx, _client)
            cli_grp^.wait_all_raising(io)

        cli_exec.run_fiber(_run_clients)
        rt[].request_stop()
        srv^.wait()
        var drain_res = rt[].drain(Duration.zero(), Duration.secs(2))
        assert_true(drain_res.graceful)

    var runtime_echoed = total_echoed.load[ordering=Ordering.acquire]()
    var c0 = shard0_conns.load[ordering=Ordering.acquire]()
    var c1 = shard1_conns.load[ordering=Ordering.acquire]()
    assert_equal(runtime_echoed, 6 * 13)
    assert_equal(c0 + c1, 6)

    # 2. Direct single-shard `CoreShard` + `FiberExecutor`
    var shard = CoreShard()
    var exec = FiberExecutor(shard)
    var local_echoed = exec.run_fiber(_run_single_shard_echo)
    assert_equal(local_echoed, 4 * 13)

    print(
        "tcp_echo OK: runtime_echoed=",
        runtime_echoed,
        "local_echoed=",
        local_echoed,
        "shard0=",
        c0,
        "shard1=",
        c1,
    )
