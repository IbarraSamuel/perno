"""Async UDP datagrams and async file I/O with linear `.closing(io)` guards.

Demonstrates:
- `UdpSocket` + `ClosingUdpSocket` (`.closing(io)`), `SockAddr.localhost(0)`, `Equatable`
- `File` + `ClosingFile` (`.closing(io)`), `OpenOptions` presets & `.with_mode(0o600)`
- Zero-copy `StringSpan` write overloads and short-I/O-safe `write_all_at` / `read_exact_at`
"""

from std.os import remove
from std.os.path import exists
from std.testing import assert_equal, assert_true

from perno import (
    CoreShard,
    FiberExecutor,
    FiberIo,
    File,
    OpenOptions,
    SockAddr,
    UdpSocket,
)


def _udp_and_fs_demo(mut io: FiberIo[], path: String) raises -> Tuple[Int, Int]:
    # 1. UDP ping-pong with `ClosingUdpSocket`, `StringSpan`, and `SockAddr` equality
    var udp_bytes: Int
    with UdpSocket.bind(io, SockAddr.localhost(0)).closing(io) as srv:
        var srv_addr = srv[].local_addr()
        with UdpSocket.bind(io, SockAddr.localhost(0)).closing(io) as cli:
            var cli_addr = cli[].local_addr()
            var msg: StringSpan = "perno-udp-ping"
            var sent = cli[].send_to(io, msg, srv_addr)
            assert_equal(sent, msg.byte_length())

            var rx = List[UInt8](length=32, fill=UInt8(0))
            var pkt = srv[].recv_from(io, Span(rx))
            assert_equal(pkt[0], sent)
            assert_true(pkt[1] == cli_addr)
            assert_equal(
                StringSpan(unsafe_from_utf8=Span(rx)[0 : pkt[0]]),
                msg,
            )

            # Echo back to sender
            _ = srv[].send_to(io, Span(rx)[0 : pkt[0]], pkt[1])
            var reply = List[UInt8](length=32, fill=UInt8(0))
            var echo = cli[].recv_from(io, Span(reply))
            assert_equal(echo[0], sent)
            assert_true(echo[1] == srv_addr)
            udp_bytes = echo[0]

    # 2. Async file write + sync + read with `OpenOptions` and `ClosingFile`
    var opts = OpenOptions.read_write_create().with_mode(0o600)
    var header: StringSpan = "perno-fs:"
    var body = String("zero-alloc-io")
    var total_len = header.byte_length() + body.byte_length()

    with File.open(io, path, opts).closing(io) as f:
        var n1 = f[].write_all_at(io, 0, header)
        var n2 = f[].write_all_at(io, n1, body)
        assert_equal(n1 + n2, total_len)
        f[].sync_all(io, full_sync=False)

    var file_bytes: Int
    with File.open_read(io, path).closing(io) as f_ro:
        var buf = List[UInt8](length=total_len, fill=UInt8(0))
        f_ro[].read_exact_at(io, 0, Span(buf))
        assert_equal(
            StringSpan(unsafe_from_utf8=Span(buf)),
            "perno-fs:zero-alloc-io",
        )
        file_bytes = len(buf)

    return (udp_bytes, file_bytes)


def main() raises:
    var path = String("/tmp/perno_example_udp_fs.dat")
    var shard = CoreShard()
    var exec = FiberExecutor(shard)

    def _entry(mut io: FiberIo[]) raises {imm path} -> Tuple[Int, Int]:
        return _udp_and_fs_demo(io, path)

    try:
        var res = exec.run_fiber(_entry)
        assert_equal(res[0], 14)
        assert_equal(res[1], 22)
        print("udp_and_fs OK: udp_bytes=", res[0], "file_bytes=", res[1])
    finally:
        if exists(path):
            try:
                remove(path)
            except:
                pass
