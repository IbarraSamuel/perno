"""Concurrent multi-shard HTTP/1.1 server with routing, pipelining, and graceful drain.

Demonstrates:
- `with Runtime(RuntimeConfig(num_p_shards=2)) as rt:` + `rt[].start_serving_all_shards(...)`
  (Linux `SO_REUSEPORT` per-shard listeners / macOS multi-shard FD handoff + `accept_resilient`)
- Zero-copy `BufLease` reads via `RecvStream.next_scoped(io)` into `BytesMut`
- SIMD `perno.bytes.find_crlf_crlf` request boundary scanning + O(1) `BytesMut.advance(...)`
- `BytesMut` as a zero-allocation `Writer` (`resp_buf.write(...)` + `reclaim_if_unique()`)
- Unified `TcpStream.write_all_with(io, span, timeout, tok)` + shard-local `LocalRc` `Service`
- Graceful two-phase shutdown via `MultiShardStopSource` & `rt[].drain(...)`
"""

from std.atomic import Atomic, Ordering
from std.memory import Pointer
from std.testing import assert_equal, assert_true

from perno import (
    Duration,
    FiberIo,
    IoError,
    IoGroup,
    LocalRc,
    Runtime,
    RuntimeConfig,
    SockAddr,
    StopToken,
    TcpStream,
)
from perno.bytes import BytesMut, find_crlf_crlf
from perno.service import MakeService, Service
from perno.spi import CoreShard, FiberExecutor, Io, Sync


struct _ShardRouterService(Copyable, Deinitable, Movable, Service):
    """Zero-atomic shard-local HTTP router using `!Send` `LocalRc[Int]`."""

    comptime Request = String
    comptime Response = StaticString
    comptime Error = IoError

    var shard_id: Int
    var hits: LocalRc[Int]

    def __init__(out self, shard_id: Int):
        self.shard_id = shard_id
        self.hits = LocalRc[Int](0)

    def call[
        I: Io
    ](
        mut self, mut io: I, var req: String, tok: StopToken
    ) raises IoError -> StaticString:
        _ = io
        _ = tok
        self.hits.as_mut_ptr()[] += 1
        return _route_response(StringSpan(req))


struct _MakeRouterService(MakeService, Movable, Sync):
    comptime Svc = _ShardRouterService

    def __init__(out self):
        pass

    def make_service(mut self, shard_idx: Int) raises -> _ShardRouterService:
        return _ShardRouterService(shard_idx)


def _route_response(req_line: StringSpan) -> StaticString:
    """Zero-allocation HTTP/1.1 static router over the request line slice."""
    if req_line.startswith("GET /health "):
        return (
            "HTTP/1.1 200 OK\r\n"
            "Content-Length: 2\r\n"
            "Connection: keep-alive\r\n\r\n"
            "OK"
        )
    if req_line.startswith("GET /items/42 "):
        return (
            "HTTP/1.1 200 OK\r\n"
            "Content-Length: 14\r\n"
            "Connection: keep-alive\r\n\r\n"
            '{"id":42,"v":1}'
        )
    return (
        "HTTP/1.1 404 Not Found\r\n"
        "Content-Length: 9\r\n"
        "Connection: keep-alive\r\n\r\n"
        "not found"
    )


def main() raises:
    var served_requests = Atomic[Int](0)
    var shard0_conns = Atomic[Int](0)
    var shard1_conns = Atomic[Int](0)
    var served_ptr = Pointer(to=served_requests).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var s0_ptr = Pointer(to=shard0_conns).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var s1_ptr = Pointer(to=shard1_conns).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    with Runtime(RuntimeConfig(num_p_shards=2)) as rt:

        def _serve_conn(
            mut cio: FiberIo[],
            var conn: TcpStream,
            shard_idx: Int,
            tok: StopToken,
        ) raises {imm served_ptr, imm s0_ptr, imm s1_ptr}:
            if shard_idx == 0:
                _ = s0_ptr[].fetch_add[ordering=Ordering.relaxed](1)
            else:
                _ = s1_ptr[].fetch_add[ordering=Ordering.relaxed](1)
            with conn^.closing(cio) as c:
                var rstream = c[].recv_stream()
                var pending = BytesMut(capacity=512)
                var resp_buf = BytesMut(capacity=256)
                var maker = _MakeRouterService()
                var svc = maker.make_service(shard_idx)
                while case .some(var chunk) = rstream.next_scoped(cio):
                    with chunk^ as data:
                        pending.extend(data)

                    # Parse all complete pipelined requests in `pending` using
                    # SIMD `find_crlf_crlf` + O(1) `BytesMut.advance(...)`,
                    # formatting into reusable `BytesMut` via `Writer`.
                    while True:
                        var hdr_end = find_crlf_crlf(pending.as_span())
                        if hdr_end < 0:
                            break
                        var end = hdr_end + 4
                        var req_line = String(
                            StringSpan(
                                unsafe_from_utf8=pending.as_span()[0:end]
                            )
                        )
                        var resp = svc.call(cio, req_line^, tok)
                        resp_buf.clear()
                        _ = resp_buf.reclaim_if_unique()
                        resp_buf.write(resp)
                        _ = c[].write_all_with(
                            cio,
                            resp_buf.as_span(),
                            Optional(Duration.secs(2)),
                            tok,
                        )
                        _ = served_ptr[].fetch_add[ordering=Ordering.relaxed](1)
                        pending.advance(end)
                svc.on_shard_shutdown(cio)

        var srv = rt[].start_serving_all_shards(
            SockAddr.localhost(0), _serve_conn
        )
        var addr = srv.local_addr()

        # Spawn 4 concurrent clients against the 2-shard HTTP server:
        #   - Client 0: pipelined keep-alive batch (GET /health + GET /items/42)
        #   - Client 1: 404 Not Found check
        #   - Client 2: sequential keep-alive pair on one TCP connection
        #   - Client 3: extra health check (ensures both shards serve traffic)
        var cli_shard = CoreShard()
        var cli_exec = FiberExecutor(cli_shard)

        def _run_clients(mut io: FiberIo[]) raises {imm addr}:
            var cli_grp = IoGroup.for_io(io)

            def _client_pipelined(mut cio: FiberIo[]) raises {imm addr}:
                with TcpStream.connect(cio, addr).closing(cio) as cli:
                    var batch: StringSpan = (
                        "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n"
                        "GET /items/42 HTTP/1.1\r\nHost: localhost\r\n\r\n"
                    )
                    _ = cli[].send_all(cio, batch)
                    var expected_len = (
                        _route_response("GET /health ").byte_length()
                        + _route_response("GET /items/42 ").byte_length()
                    )
                    var rx = List[UInt8](length=expected_len, fill=UInt8(0))
                    cli[].recv_exact(cio, Span(rx))
                    var body = StringSpan(unsafe_from_utf8=Span(rx))
                    assert_true(body.startswith("HTTP/1.1 200 OK"))
                    assert_true(body.endswith('{"id":42,"v":1}'))

            def _client_not_found(mut cio: FiberIo[]) raises {imm addr}:
                with TcpStream.connect(cio, addr).closing(cio) as cli:
                    _ = cli[].send_all(
                        cio, "GET /missing HTTP/1.1\r\nHost: localhost\r\n\r\n"
                    )
                    var expected_len = _route_response(
                        "GET /missing "
                    ).byte_length()
                    var rx = List[UInt8](length=expected_len, fill=UInt8(0))
                    cli[].recv_exact(cio, Span(rx))
                    var body = StringSpan(unsafe_from_utf8=Span(rx))
                    assert_true(body.startswith("HTTP/1.1 404 Not Found"))
                    assert_true(body.endswith("not found"))

            def _client_keepalive(mut cio: FiberIo[]) raises {imm addr}:
                with TcpStream.connect(cio, addr).closing(cio) as cli:
                    var expected_len = _route_response(
                        "GET /health "
                    ).byte_length()
                    var rx = List[UInt8](length=expected_len, fill=UInt8(0))
                    for _ in range(2):
                        _ = cli[].send_all(
                            cio,
                            "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n",
                        )
                        cli[].recv_exact(cio, Span(rx))
                        assert_true(
                            StringSpan(unsafe_from_utf8=Span(rx)).endswith("OK")
                        )

            def _client_health(mut cio: FiberIo[]) raises {imm addr}:
                with TcpStream.connect(cio, addr).closing(cio) as cli:
                    _ = cli[].send_all(
                        cio, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n"
                    )
                    var expected_len = _route_response(
                        "GET /health "
                    ).byte_length()
                    var rx = List[UInt8](length=expected_len, fill=UInt8(0))
                    cli[].recv_exact(cio, Span(rx))
                    assert_true(
                        StringSpan(unsafe_from_utf8=Span(rx)).endswith("OK")
                    )

            cli_grp.spawn(io, _client_pipelined)
            cli_grp.spawn(io, _client_not_found)
            cli_grp.spawn(io, _client_keepalive)
            cli_grp.spawn(io, _client_health)
            cli_grp^.wait_all_raising(io)

        cli_exec.run_fiber(_run_clients)
        rt[].request_stop()
        srv^.wait()
        var drain_res = rt[].drain(Duration.zero(), Duration.secs(2))
        assert_true(drain_res.graceful)

    var served = served_requests.load[ordering=Ordering.acquire]()
    var c0 = shard0_conns.load[ordering=Ordering.acquire]()
    var c1 = shard1_conns.load[ordering=Ordering.acquire]()
    assert_equal(served, 6)
    assert_equal(c0 + c1, 4)
    print(
        "http_server OK: served_requests=",
        served,
        "shard0=",
        c0,
        "shard1=",
        c1,
    )
