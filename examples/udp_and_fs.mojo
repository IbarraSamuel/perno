"""Event-driven proactor UDP datagrams and async file I/O with linear `.closing(io)` guards.

Demonstrates:
- Proactor-backed `UdpSocket` (`recv_from`, `recv_from_timeout`, `send_to`, zero polling spin)
  with linear `ClosingUdpSocket` (`.closing(io)`), `SockAddr.localhost(0)`, and `Equatable`
- `File` + `ClosingFile` (`.closing(io)`), `OpenOptions` presets & `.with_mode(0o600)`,
  and `File.metadata(io)` (`fstat` size & regular-file check)
- Zero-copy `StringSpan` write overloads and short-I/O-safe `write_all_at` / `read_exact_at`
"""

from std.os import remove
from std.os.path import exists
from std.testing import assert_equal, assert_true

from perno import (
    Duration,
    FiberIo,
    File,
    IoError,
    OpenOptions,
    SockAddr,
    UdpSocket,
)
from perno.spi import CoreShard, FiberExecutor


def _udp_and_fs_demo(
    mut io: FiberIo[], path: String
) raises -> Tuple[Int, Int, Bool]:
    # 1. Event-driven proactor UDP ping-pong + `TimingWheel`-backed `recv_from_timeout`
    var udp_bytes: Int
    var udp_timed_out = False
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

            # Echo back to sender and receive with a proactor-backed deadline
            _ = srv[].send_to(io, Span(rx)[0 : pkt[0]], pkt[1])
            var reply = List[UInt8](length=32, fill=UInt8(0))
            var echo = cli[].recv_from_timeout(
                io, Span(reply), Duration.ms(500)
            )
            assert_equal(echo[0], sent)
            assert_true(echo[1] == srv_addr)
            udp_bytes = echo[0]

            # Verify event-driven `recv_from_timeout` raises `IoError.TIMED_OUT` when idle
            try:
                _ = cli[].recv_from_timeout(io, Span(reply), Duration.ms(5))
            except err:
                udp_timed_out = err == IoError.TIMED_OUT

    # 2. Async file write + sync + `File.metadata(io)` + read with `OpenOptions` and `ClosingFile`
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
        var meta = f_ro[].metadata(io)
        assert_true(meta.is_file())
        assert_equal(meta.size, Int64(total_len))

        var buf = List[UInt8](length=Int(meta.size), fill=UInt8(0))
        f_ro[].read_exact_at(io, 0, Span(buf))
        assert_equal(
            StringSpan(unsafe_from_utf8=Span(buf)),
            "perno-fs:zero-alloc-io",
        )
        file_bytes = len(buf)

    return (udp_bytes, file_bytes, udp_timed_out)


def main() raises:
    var path = String("/tmp/perno_example_udp_fs.dat")
    var shard = CoreShard()
    var exec = FiberExecutor(shard)

    def _entry(mut io: FiberIo[]) raises {imm path} -> Tuple[Int, Int, Bool]:
        return _udp_and_fs_demo(io, path)

    try:
        var res = exec.run_fiber(_entry)
        assert_equal(res[0], 14)
        assert_equal(res[1], 22)
        assert_true(res[2], "expected idle UDP recv_from_timeout to time out")
        print(
            "udp_and_fs OK: udp_bytes=",
            res[0],
            "file_bytes=",
            res[1],
            "udp_timed_out=",
            res[2],
        )
    finally:
        if exists(path):
            try:
                remove(path)
            except:
                pass
