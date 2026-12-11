"""Event-driven proactor UDP datagrams and async file I/O with linear `.closing(io)` guards.

Demonstrates:
- Proactor-backed `UdpSocket` (`recv_from`, `recv_from_timeout`, `send_to`, zero polling spin)
  with linear `ClosingUdpSocket` (`.closing(io)`), `SockAddr.localhost(0)`, and `Equatable`
- `File` + `ClosingFile` (`.closing(io)`), `OpenOptions` presets (`create_new(0o600)` with
  `O_EXCL | O_NOFOLLOW`), TOCTOU-free `File.open_dir` / `File.open_at(..., with_no_follow(True))`,
  `File.create_unique_at`, linear `ClosingTempFile`, dirfd-relative `remove_file_at`,
  off-reactor `canonicalize(io, path)`, and `File.metadata(io)` (`io_fstat`)
- Zero-copy `StringSpan` write overloads and short-I/O-safe `write_all_at` / `read_exact_at`
"""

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
from perno.spi import (
    ClosingTempFile,
    CoreShard,
    FiberExecutor,
    canonicalize,
    create_dir,
    random_u64,
    remove_dir,
    remove_file,
    remove_file_at,
)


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

    # 2. Async file write + sync + TOCTOU-free `File.open_dir` / `File.open_at`
    #    (`with_no_follow(True)`) + `canonicalize(io, ...)` + `File.metadata(io)`.
    var dir_path = path
    var file_name = String("demo.dat")
    var full_path = dir_path + "/" + file_name
    create_dir(io, dir_path)
    var file_bytes: Int
    try:
        var opts = OpenOptions.read_write_create().with_mode(0o600)
        var header: StringSpan = "perno-fs:"
        var body = String("zero-alloc-io")
        var total_len = header.byte_length() + body.byte_length()

        with File.open(io, full_path, opts).closing(io) as f:
            var n1 = f[].write_all_at(io, 0, header)
            var n2 = f[].write_all_at(io, n1, body)
            assert_equal(n1 + n2, total_len)
            f[].sync_all(io, full_sync=False)

        var canon = canonicalize(io, full_path)
        assert_true(canon.endswith("/demo.dat"))

        with File.open_dir(io, dir_path).closing(io) as dir_f:
            with File.open_at(
                io,
                dir_f.fd(),
                file_name,
                OpenOptions.read_only().with_no_follow(True),
            ).closing(io) as f_ro:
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

            # 3. TOCTOU-free unique temp files (`O_CREAT | O_EXCL | O_NOFOLLOW`, 0o600)
            #    plus linear `ClosingTempFile` (auto-close + `remove_file_at` on exit).
            var spool_f, spool_name = File.create_unique_at(
                io, dir_f.fd(), "spool_", 0o600
            )
            _ = spool_f.write_all_at(io, 0, "spooled")
            spool_f^.close(io)
            remove_file_at(io, dir_f.fd(), spool_name)

            var ephemeral_name: String
            with ClosingTempFile.create_at(io, dir_f.fd(), "tmp_") as tmp:
                ephemeral_name = tmp.rel_name()
                _ = tmp.write_all_at(io, 0, "auto-cleaned")
            var unlinked = False
            try:
                var check_f = File.open_at(io, dir_f.fd(), ephemeral_name)
                check_f^.close(io)
            except err:
                unlinked = err == IoError.NOENT
            assert_true(unlinked, "ClosingTempFile must unlink on scope exit")
    finally:
        try:
            remove_file(io, full_path)
        except _:
            pass
        try:
            remove_dir(io, dir_path)
        except _:
            pass

    return (udp_bytes, file_bytes, udp_timed_out)


def main() raises:
    var dir_path = String(t"/tmp/perno_example_udp_fs_{random_u64()}")
    var shard = CoreShard()
    var exec = FiberExecutor(shard)

    def _entry(
        mut io: FiberIo[],
    ) raises {imm dir_path} -> Tuple[Int, Int, Bool]:
        return _udp_and_fs_demo(io, dir_path)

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
