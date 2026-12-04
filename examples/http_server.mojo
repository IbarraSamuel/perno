"""Concurrent HTTP/1.1 server with routing, pipelining, and graceful shutdown.

Demonstrates:
- `with Runtime(RuntimeConfig(num_p_shards=2)) as rt:` + `rt[].run_fiber(...)`
- Zero-copy `BufLease` request parsing via `RecvStream.next_scoped(io)`
- Zero-copy `StringSpan` responses over keep-alive and HTTP/1.1 pipelined requests
- Move-capturing `IoGroup.spawn(io, stream^, ...)` with linear `ClosingListener`/`ClosingStream`
- Graceful shutdown via `StopSource` + `TcpListener.accept_stoppable`
"""

from std.testing import assert_equal, assert_true

from perno import (
    DefaultProactor,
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


def _find_crlf_crlf(data: Span[UInt8, _], start: Int) -> Int:
    """Returns the byte index right after `\\r\\n\\r\\n`, or -1 if incomplete.
    """
    var n = len(data)
    var i = start
    while i + 3 < n:
        if (
            data[i] == 13
            and data[i + 1] == 10
            and data[i + 2] == 13
            and data[i + 3] == 10
        ):
            return i + 4
        i += 1
    return -1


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


def _run_http_server_demo(mut io: FiberIo[]) raises -> Int:
    with TcpListener.bind(io, SockAddr.localhost(0)).closing(io) as listener:
        var addr = listener[].local_addr()
        var stop_src = StopSource()
        var srv_grp = IoGroup.for_io(io)
        var served_requests = 0

        def _accept_loop(
            mut sio: FiberIo[], var tok: StopToken
        ) raises {var listener, mut served_requests}:
            var conn_grp = IoGroup.for_io(sio)
            while True:
                var stream: TcpStream[DefaultProactor.Fd]
                try:
                    stream = listener[].accept_stoppable(sio, tok)
                except err:
                    if err == IoError.STOPPED or err == IoError.CANCELED:
                        break
                    raise err

                def _serve_conn(
                    mut cio: FiberIo[],
                    var conn: TcpStream[DefaultProactor.Fd],
                ) raises {mut served_requests}:
                    with conn^.closing(cio) as c:
                        var rstream = c[].recv_stream()
                        var pending = List[UInt8](capacity=512)
                        while case .some(var chunk) = rstream.next_scoped(cio):
                            with chunk^ as data:
                                for i in range(len(data)):
                                    pending.append(data[i])

                            # Parse all complete pipelined requests in `pending`.
                            var pos = 0
                            while True:
                                var end = _find_crlf_crlf(Span(pending), pos)
                                if end < 0:
                                    break
                                var req_slice = StringSpan(
                                    unsafe_from_utf8=Span(pending)[pos:end]
                                )
                                var resp = _route_response(req_slice)
                                _ = c[].send_all(cio, resp)
                                served_requests += 1
                                pos = end

                            if pos > 0:
                                var rem = len(pending) - pos
                                for k in range(rem):
                                    pending[k] = pending[pos + k]
                                pending.shrink(rem)

                conn_grp.spawn(sio, stream^, _serve_conn)
            conn_grp^.wait_all_raising(sio)

        srv_grp.spawn(io, stop_src.token(), _accept_loop)

        # Spawn 3 concurrent clients:
        #   - Client 0: pipelined keep-alive batch (GET /health + GET /items/42)
        #   - Client 1: 404 Not Found check
        #   - Client 2: sequential keep-alive pair on one TCP connection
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
                var expected_len = _route_response("GET /health ").byte_length()
                var rx = List[UInt8](length=expected_len, fill=UInt8(0))
                for _ in range(2):
                    _ = cli[].send_all(
                        cio, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n"
                    )
                    cli[].recv_exact(cio, Span(rx))
                    assert_true(
                        StringSpan(unsafe_from_utf8=Span(rx)).endswith("OK")
                    )

        cli_grp.spawn(io, _client_pipelined)
        cli_grp.spawn(io, _client_not_found)
        cli_grp.spawn(io, _client_keepalive)
        cli_grp^.wait_all_raising(io)

        _ = stop_src.request_stop(io.worker())
        srv_grp^.wait_all_raising(io)
        return served_requests


def main() raises:
    var served: Int
    with Runtime(RuntimeConfig(num_p_shards=2)) as rt:
        served = rt[].run_fiber(_run_http_server_demo)
    assert_equal(served, 5)
    print("http_server OK: served_requests=", served)
