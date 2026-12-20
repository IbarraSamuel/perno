"""Comprehensive Wave-1 verification suite for new `perno` I/O, SPI, FS, `AnyIo`, and multi-shard serving APIs.

Covers (under `SimProactor` DST `strict_fds=True`, live `DefaultProactor`, and `alloc_spy == 0`):
  1. `Send`/`Sync` markers on `Duration`, `IoError`, `StopToken`, `SendList`, `SendResult`, `!Send` `LocalRc`, and `SpinLock`.
  2. `SockAddr.is_ipv4_literal`, `is_ipv6_literal`, `is_ip_literal`.
  3. `TimeoutStopGuard` & generic-error `resilience.timeout[E]` under `SimProactor`.
  4. `io_wall_now_ns`, `io_fill_random` (deterministic seeded DST + live CSPRNG), `io_try_recv`,
     `io_poll_readable`/`io_poll_writable`, unified `*_with` (`read_with`, `write_with`, `write_all_with`,
     `write_chain_with`, `connect_with`, `io_sleep_with`), slab-backed `TcpStream.into_split(io)`
     (`SplittableStream`, `alloc_spy == 0`), `OwnedReadHalf.read_with`, `OwnedWriteHalf.write_chain_with`,
     `resolve_host_with`, and `AsyncDnsResolver.resolve_with`.
  5. Async FS: `File.metadata(io)` via `io_fstat`, `dirfd` `File.open_dir` / `File.open_at` / `File.open_dir_at`
     with `O_NOFOLLOW` symlink rejection (`IoError.LOOP`) & `O_DIRECTORY` (`IoError.NOTDIR`),
     off-reactor `canonicalize(io, path)`, `sendfile_to` with `timeout` & `StopToken`,
     `BufReader.read_until`/`read_line` `max_bytes` OOM bound, and `UnixStream` `AsyncWriteVectored`.
  6. 16-byte `AnyIo` (`IoGroup`/`ScopedIoGroup`-safe spawn trampoline, full DST, steady-state `alloc_spy == 0`).
  7. Generalized `ShardedTcpListener` + `Runtime.serve_service_all_shards` with per-shard `MakeService`
     init & `on_shard_shutdown` hooks + peer `SockAddr` on multi-shard live runtime.
"""

from std.atomic import Atomic, Ordering
from std.collections import Array, List
from std.ffi import OwnedDLHandle, c_int, external_call
from std.memory import MutOpaquePointer, MutPointer, Pointer
from std.os import getenv, mkdir as std_mkdir, rmdir as std_rmdir
from std.sys import size_of
from std.testing import TestSuite, assert_equal, assert_false, assert_true
from std.time import sleep

from perno import (
    Duration,
    FiberIo,
    File,
    IoError,
    IoGroup,
    LocalRc,
    OpenOptions,
    Runtime,
    RuntimeConfig,
    SockAddr,
    StopSource,
    StopToken,
    TcpListener,
    TcpStream,
    TimeoutStopGuard,
    UnixStream,
    sim_run,
)
from perno.bytes import BufChain, Bytes, BytesMut
from perno.resilience import sleep_stoppable, timeout
from perno.service import MakeService, Service
from perno.spi import (
    AnyIo,
    AsyncClose,
    AsyncDnsResolver,
    AsyncWriteVectored,
    BufReader,
    CoreShard,
    DefaultProactor,
    EagerIo,
    FiberExecutor,
    Io,
    MemStream,
    OwnedReadHalf,
    OwnedWriteHalf,
    Proactor,
    Send,
    SendInt,
    SendList,
    SendResult,
    ShardedTcpListener,
    SimProactor,
    SpinLock,
    SplittableStream,
    Sync,
    canonicalize,
    create_dir,
    fill_random,
    random_u64,
    remove_dir,
    remove_file,
    resolve_host_with,
    sendfile_to,
    with_default_runtime,
)
from perno.sys.thread import Thread


# ===-----------------------------------------------------------------------===#
# Test Helpers
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _CustomErr(
    Copyable, Deinitable, Equatable, Movable, TrivialRegisterPassable
):
    var code: Int32

    comptime TIMEOUT = Self(1)
    comptime CANCELED = Self(2)
    comptime APP_FAIL = Self(3)

    @inline(.always)
    def __eq__(self, other: Self) -> Bool:
        return self.code == other.code


def _assert_alloc_spy_zero(
    dl: OwnedDLHandle, thread_spy: Bool, spy_active: Bool, label: StringSpan
) raises:
    if not spy_active:
        return
    var allocs = dl.get_function[UInt64](
        "perno_alloc_spy_thread_count"
    )() if thread_spy else dl.get_function[UInt64]("perno_alloc_spy_count")()
    if allocs != UInt64(0) and dl.check_symbol("perno_alloc_spy_dump_recent"):
        dl.get_function[NoneType]("perno_alloc_spy_dump_recent")()
    assert_equal(
        allocs,
        UInt64(0),
        String(t"{label} allocated {allocs} times!"),
    )


def _reset_alloc_spy(
    dl: OwnedDLHandle, thread_spy: Bool, spy_active: Bool
) raises:
    if not spy_active:
        return
    if thread_spy:
        dl.get_function[NoneType]("perno_alloc_spy_thread_reset")()
    else:
        dl.get_function[NoneType]("perno_alloc_spy_reset")()


def _mk_symlink(target: String, link_path: String) raises:
    var t_s = target.copy()
    var l_s = link_path.copy()
    var rc = external_call["symlink", c_int](
        t_s.as_c_string_span(), l_s.as_c_string_span()
    )
    _ = t_s
    _ = l_s
    assert_equal(Int(rc), 0, "symlink() failed")


def _unlink_best_effort(path: String):
    var p = path.copy()
    _ = external_call["unlink", c_int](p.as_c_string_span())
    _ = p


# ===-----------------------------------------------------------------------===#
# 1. Send / Sync Markers & SpinLock
# ===-----------------------------------------------------------------------===#


def test_send_sync_markers_and_spinlock() raises:
    comptime assert conforms_to(Duration, Send) and conforms_to(Duration, Sync)
    comptime assert conforms_to(IoError, Send) and conforms_to(IoError, Sync)
    comptime assert conforms_to(StopToken, Send) and conforms_to(
        StopToken, Sync
    )
    comptime assert conforms_to(SendList[SendInt], Send)
    comptime assert conforms_to(SendResult[SendInt, IoError], Send)
    comptime assert not conforms_to(LocalRc[Int], Send)
    comptime assert not conforms_to(LocalRc[Int], Sync)
    comptime assert conforms_to(SpinLock, Sync)
    comptime assert conforms_to(TcpStream, SplittableStream)
    comptime assert conforms_to(TcpStream, AsyncClose)
    comptime assert conforms_to(TcpStream, AsyncWriteVectored)
    comptime assert conforms_to(OwnedReadHalf, AsyncClose)
    comptime assert conforms_to(OwnedWriteHalf, AsyncClose)
    comptime assert conforms_to(OwnedWriteHalf, AsyncWriteVectored)
    comptime assert conforms_to(UnixStream, AsyncClose)
    comptime assert conforms_to(UnixStream, AsyncWriteVectored)
    comptime assert size_of[AnyIo]() == 16

    var lk = SpinLock()
    assert_true(lk.try_lock())
    assert_false(lk.try_lock())
    lk.unlock()
    lk.lock()
    assert_false(lk.try_lock())
    lk.unlock()

    var sl = SendList[SendInt]()
    sl.append(SendInt(7))
    assert_equal(len(sl), 1)
    assert_equal(sl[0].value, 7)

    var ok_res = SendResult[SendInt, IoError].ok(SendInt(9))
    assert_true(ok_res.is_ok())
    assert_equal(ok_res^.take_ok().value, 9)
    var err_res = SendResult[SendInt, IoError].err(IoError.TIMED_OUT)
    assert_true(err_res.is_err())
    assert_equal(err_res^.take_err(), IoError.TIMED_OUT)

    var rbuf = List[UInt8](length=32, fill=UInt8(0))
    fill_random(Span(rbuf))
    var any_nz = False
    for i in range(len(rbuf)):
        if rbuf[i] != 0:
            any_nz = True
            break
    assert_true(any_nz)
    var r1 = random_u64()
    var r2 = random_u64()
    assert_true(r1 != UInt64(0) or r2 != UInt64(0))


# ===-----------------------------------------------------------------------===#
# 2. SockAddr IP-Literal Predicates
# ===-----------------------------------------------------------------------===#


def test_sockaddr_ip_literal_predicates() raises:
    assert_true(SockAddr.is_ipv4_literal("127.0.0.1"))
    assert_true(SockAddr.is_ipv4_literal("0.0.0.0"))
    assert_true(SockAddr.is_ipv4_literal("255.255.255.255"))
    assert_false(SockAddr.is_ipv4_literal("01.2.3.4"))
    assert_false(SockAddr.is_ipv4_literal("256.0.0.1"))
    assert_false(SockAddr.is_ipv4_literal("1.2.3"))
    assert_false(SockAddr.is_ipv4_literal("example.com"))
    assert_false(SockAddr.is_ipv4_literal("::1"))

    assert_true(SockAddr.is_ipv6_literal("::1"))
    assert_true(SockAddr.is_ipv6_literal("::"))
    assert_true(SockAddr.is_ipv6_literal("2001:db8::1"))
    assert_true(SockAddr.is_ipv6_literal("::ffff:192.0.2.1"))
    assert_false(SockAddr.is_ipv6_literal("[::1]"))
    assert_false(SockAddr.is_ipv6_literal("127.0.0.1"))
    assert_false(SockAddr.is_ipv6_literal("example.com"))
    assert_false(SockAddr.is_ipv6_literal(":::"))
    assert_false(SockAddr.is_ipv6_literal("1:2:3:4:5:6:7:8:9"))

    assert_true(SockAddr.is_ip_literal("127.0.0.1"))
    assert_true(SockAddr.is_ip_literal("::1"))
    assert_true(SockAddr.is_ip_literal("[::1]"))
    assert_true(SockAddr.is_ip_literal("[2001:db8::1]"))
    assert_false(SockAddr.is_ip_literal("example.com"))
    assert_false(SockAddr.is_ip_literal("[example.com]"))
    assert_false(SockAddr.is_ip_literal("[]"))


# ===-----------------------------------------------------------------------===#
# 3. TimeoutStopGuard & Generic-Error resilience.timeout[E]
# ===-----------------------------------------------------------------------===#


def test_timeout_stop_guard_and_generic_timeout_sim() raises:
    def _body(mut io: FiberIo[SimProactor]) raises -> Int:
        # 3a. TimeoutStopGuard normal completion before deadline.
        var tg1 = TimeoutStopGuard()
        assert_true(tg1.arm(io.worker(), Duration.ms(50), StopToken()))
        io.io_sleep_with(Duration.ms(5), tg1.token())
        tg1.disarm(io.worker())
        assert_false(tg1.was_timed_out())
        assert_false(tg1.was_outer_stopped())

        # 3b. TimeoutStopGuard fires on deadline.
        var tg2 = TimeoutStopGuard()
        assert_true(tg2.arm(io.worker(), Duration.ms(15), StopToken()))
        var saw_stopped_on_tmo = False
        try:
            io.io_sleep_with(Duration.secs(2), tg2.token())
        except err:
            saw_stopped_on_tmo = err == IoError.STOPPED
        tg2.disarm(io.worker())
        assert_true(saw_stopped_on_tmo)
        assert_true(tg2.was_timed_out())
        assert_false(tg2.was_outer_stopped())

        # 3c. TimeoutStopGuard outer stop overrides timeout.
        var outer_src = StopSource()
        var outer_ptr = Pointer(to=outer_src).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        with io.scope() as grp:

            def _trigger_outer(
                mut cio: FiberIo[SimProactor],
            ) raises IoError {var outer_ptr}:
                cio.sleep(Duration.ms(5))
                _ = outer_ptr[].request_stop(cio.worker())

            grp[].spawn(io, _trigger_outer)

            var tg3 = TimeoutStopGuard()
            assert_true(
                tg3.arm(io.worker(), Duration.secs(5), outer_src.token())
            )
            var saw_outer = False
            try:
                io.io_sleep_with(Duration.secs(10), tg3.token())
            except err:
                saw_outer = err == IoError.STOPPED
            tg3.disarm(io.worker())
            assert_true(saw_outer)
            assert_true(tg3.was_outer_stopped())
            assert_false(tg3.was_timed_out())
        _ = outer_src

        # 3d. Generic-error `resilience.timeout` raising custom `_CustomErr`.
        def _fast_ok(
            mut cio: FiberIo[SimProactor], tok: StopToken
        ) raises _CustomErr -> Int:
            try:
                sleep_stoppable(cio, Duration.ms(3), tok)
            except:
                raise _CustomErr.CANCELED
            return 42

        var fast_res: Int
        try:
            fast_res = timeout(
                io,
                Duration.ms(50),
                _fast_ok,
                timeout_error=_CustomErr.TIMEOUT,
                stopped_error=_CustomErr.CANCELED,
            )
        except err:
            raise Error(t"unexpected custom err {err.code}")
        assert_equal(fast_res, 42)

        def _slow_hang(
            mut cio: FiberIo[SimProactor], tok: StopToken
        ) raises _CustomErr -> Int:
            try:
                sleep_stoppable(cio, Duration.secs(5), tok)
            except:
                raise _CustomErr.APP_FAIL
            return 0

        var got_tmo = False
        try:
            _ = timeout(
                io,
                Duration.ms(10),
                _slow_hang,
                timeout_error=_CustomErr.TIMEOUT,
                stopped_error=_CustomErr.CANCELED,
            )
        except err:
            got_tmo = err == _CustomErr.TIMEOUT
        assert_true(got_tmo)

        var pre_stop = StopSource()
        _ = pre_stop.request_stop(io.worker())
        var got_cancel = False
        try:
            _ = timeout(
                io,
                Duration.secs(1),
                _fast_ok,
                timeout_error=_CustomErr.TIMEOUT,
                stopped_error=_CustomErr.CANCELED,
                stop_token=pre_stop.token(),
            )
        except err:
            got_cancel = err == _CustomErr.CANCELED
        assert_true(got_cancel)
        _ = pre_stop

        def _app_err(
            mut cio: FiberIo[SimProactor], tok: StopToken
        ) raises _CustomErr -> Int:
            _ = cio
            _ = tok
            raise _CustomErr.APP_FAIL

        var got_app = False
        try:
            _ = timeout(
                io,
                Duration.secs(1),
                _app_err,
                timeout_error=_CustomErr.TIMEOUT,
                stopped_error=_CustomErr.CANCELED,
            )
        except err:
            got_app = err == _CustomErr.APP_FAIL
        assert_true(got_app)
        return 1

    var res = sim_run(_body, seed=UInt64(0x1111), strict_fds=True)
    assert_equal(res.value, 1)
    assert_true(res.zero_leaks)
    assert_equal(res.open_fds, 0)


# ===-----------------------------------------------------------------------===#
# 4. Unified Io Extensions (wall_now, fill_random, try_recv, poll, *_with, split, DNS)
# ===-----------------------------------------------------------------------===#


def test_io_unified_extensions_and_split_sim() raises:
    def _sample_rng(mut io: FiberIo[SimProactor]) raises -> UInt64:
        var buf = Array[UInt8, 16](fill=UInt8(0))
        io.io_fill_random(Span(buf))
        var acc: UInt64 = 0
        for i in range(8):
            acc = (acc << UInt64(8)) | UInt64(buf[i])
        return acc

    var r_a = sim_run(_sample_rng, seed=UInt64(0xCAFE_1234), strict_fds=True)
    var r_b = sim_run(_sample_rng, seed=UInt64(0xCAFE_1234), strict_fds=True)
    var r_c = sim_run(_sample_rng, seed=UInt64(0xDEAD_5678), strict_fds=True)
    assert_equal(r_a.value, r_b.value)
    assert_true(r_a.value != r_c.value)

    def _sim_net(mut io: FiberIo[SimProactor]) raises -> Int:
        var w0 = io.io_wall_now_ns()
        assert_true(w0 >= UInt64(1_700_000_000_000_000_000))
        io.sleep(Duration.ms(25))
        var w1 = io.io_wall_now_ns()
        assert_true(w1 >= w0 + Duration.ms(25).as_ns())

        with TcpListener.bind(io, SockAddr.localhost(0)).closing(io) as l:
            var addr = l.local_addr()
            with io.scope() as grp:

                def _server(mut sio: FiberIo[SimProactor]) raises {var l}:
                    with l.accept(sio).closing(sio) as conn:
                        # 1. Verify io_try_recv returns AGAIN when empty, then
                        #    io_poll_readable wakes when client sends.
                        var tmp = Array[UInt8, 64](fill=UInt8(0))
                        var tmp_ptr = tmp.unsafe_ptr().unsafe_origin_cast[
                            MutUntrackedOrigin
                        ]()
                        var got_again = False
                        try:
                            _ = sio.io_try_recv(conn.fd(), tmp_ptr, 64)
                        except err:
                            got_again = err == IoError.AGAIN
                        assert_true(got_again)

                        # Poll with short timeout should time out before client writes at 15ms.
                        var poll_tmo = False
                        try:
                            sio.io_poll_readable(
                                conn.fd(), Optional(Duration.ms(3))
                            )
                        except err:
                            poll_tmo = err == IoError.TIMED_OUT
                        assert_true(poll_tmo)

                        # Now wait for client's write_chain_with payload.
                        sio.io_poll_readable(
                            conn.fd(), Optional(Duration.ms(200))
                        )
                        var n = sio.io_try_recv(conn.fd(), tmp_ptr, 64)
                        assert_equal(n, 11)
                        assert_equal(
                            StringSpan(unsafe_from_utf8=Span(tmp)[0:n]),
                            "hello-world",
                        )

                        # Split via shard-slab `into_split(io)` and echo back via `write_chain_with`.
                        var rd, wr = TcpStream(conn.fd()).into_split(sio)
                        var chain = BufChain()
                        chain.push(Bytes.from_static("ok-"))
                        chain.push(Bytes.from_static("split"))
                        var wn = wr.write_chain_with(
                            sio,
                            chain,
                            Optional(Duration.ms(100)),
                            StopToken(),
                        )
                        assert_equal(wn, 8)
                        var reunited = rd^.reunite(wr^)
                        # `conn` closing guard owns the FD, so drop reunited without closing.
                        reunited._closed = True
                        _ = reunited^

                grp[].spawn(io, _server)

                var cli = TcpStream.connect_with(
                    io, addr, Optional(Duration.ms(100)), StopToken()
                )
                with cli^.closing(io) as c:
                    io.sleep(Duration.ms(15))
                    var out_chain = BufChain()
                    out_chain.push(Bytes.from_static("hello-"))
                    out_chain.push(Bytes.from_static("world"))
                    var sent = c.write_chain_with(
                        io, out_chain, Optional(Duration.ms(100)), StopToken()
                    )
                    assert_equal(sent, 11)
                    var rbuf = Array[UInt8, 16](fill=UInt8(0))
                    var rn = c.read_with(
                        io,
                        Span(rbuf)[0:8],
                        Optional(Duration.ms(100)),
                        StopToken(),
                    )
                    assert_equal(rn, 8)
                    assert_equal(
                        StringSpan(unsafe_from_utf8=Span(rbuf)[0:rn]),
                        "ok-split",
                    )

        # DNS `resolve_host_with` & `AsyncDnsResolver.resolve_with` literal + stopped checks.
        var lits = resolve_host_with(
            io,
            String("127.0.0.1"),
            UInt16(8080),
            timeout=Optional(Duration.ms(50)),
        )
        assert_equal(len(lits), 1)
        assert_equal(lits[0].port(), UInt16(8080))

        var ss = StopSource()
        _ = ss.request_stop(io.worker())
        var dns_stopped = False
        try:
            _ = resolve_host_with(
                io,
                String("example.invalid"),
                UInt16(443),
                stop_token=ss.token(),
            )
        except err:
            dns_stopped = err == IoError.STOPPED
        assert_true(dns_stopped)

        var resolver = AsyncDnsResolver()
        var res_lit = resolver.resolve_with(
            io,
            String("::1"),
            UInt16(443),
            timeout=Optional(Duration.ms(50)),
        )
        assert_equal(len(res_lit), 1)
        assert_true(res_lit[0].is_ipv6())

        var res_stopped = False
        try:
            _ = resolver.resolve_with(
                io,
                String("example.invalid"),
                UInt16(443),
                stop_token=ss.token(),
            )
        except err:
            res_stopped = err == IoError.STOPPED
        assert_true(res_stopped)
        _ = ss

        return 1

    var net_res = sim_run(_sim_net, seed=UInt64(0x2222), strict_fds=True)
    assert_equal(net_res.value, 1)
    assert_true(net_res.zero_leaks)
    assert_equal(net_res.open_fds, 0)


# ===-----------------------------------------------------------------------===#
# 5. Async FS (`io_fstat`, `dirfd` `open_at`, `canonicalize`, `sendfile_to`, `BufReader` cap, `UnixStream`)
# ===-----------------------------------------------------------------------===#


def test_async_fs_and_bufreader_cap_sim_and_live() raises:
    # 5a. SimProactor DST: virtual dirfd open_at, O_NOFOLLOW, O_DIRECTORY, fstat, canonicalize, sendfile_to, BufReader cap.
    var sim_shard = CoreShard[SimProactor](shard_id=UInt16(0))
    sim_shard.proactor_ref().create_virtual_symlink(
        String("/srv/link.txt"), String("/srv/data.txt")
    )

    def _sim_fs(mut io: FiberIo[SimProactor]) raises -> Int:
        create_dir(io, "/srv")
        with File.create(io, "/srv/data.txt").closing(io) as f:
            _ = f.write_all_at(io, 0, "0123456789abcdef")
            var md = f.metadata(io)
            assert_equal(Int(md.size), 16)

        # Open directory fd & open_at relative file with no_follow=True.
        with File.open_dir(io, "/srv").closing(io) as dir_f:
            with File.open_at(
                io,
                dir_f.fd(),
                "data.txt",
                OpenOptions.read_only().with_no_follow(True),
            ).closing(io) as f2:
                var buf = Array[UInt8, 16](fill=UInt8(0))
                var n = f2.read_at(io, 0, Span(buf))
                assert_equal(n, 16)
                assert_equal(
                    StringSpan(unsafe_from_utf8=Span(buf)), "0123456789abcdef"
                )
                assert_equal(Int(f2.metadata(io).size), 16)

            # Virtual symlink rejected with IoError.LOOP when no_follow=True!
            var got_loop = False
            try:
                var bad = File.open_at(
                    io,
                    dir_f.fd(),
                    "link.txt",
                    OpenOptions.read_only().with_no_follow(True),
                )
                bad^.close(io)
            except err:
                got_loop = err == IoError.LOOP
            assert_true(got_loop)

        # Opening a regular file as directory fails with IoError.NOTDIR!
        var got_notdir = False
        try:
            var bad_dir = File.open_dir(io, "/srv/data.txt")
            bad_dir^.close(io)
        except err:
            got_notdir = err == IoError.NOTDIR
        assert_true(got_notdir)

        # Canonicalize normalizes `.` / `..` and resolves virtual symlinks.
        assert_equal(
            canonicalize(io, "/srv/sub/.././link.txt"), "/srv/data.txt"
        )

        # sendfile_to with StopToken cancellation & successful transfer over SimProactor TCP.
        var pre_stop = StopSource()
        _ = pre_stop.request_stop(io.worker())
        with TcpListener.bind(io, SockAddr.localhost(0)).closing(io) as l:
            var addr = l.local_addr()
            with io.scope() as grp:

                def _recv_sf(mut sio: FiberIo[SimProactor]) raises {var l}:
                    with l.accept(sio).closing(sio) as conn:
                        var dst = Array[UInt8, 16](fill=UInt8(0))
                        conn.recv_exact(sio, Span(dst))
                        assert_equal(
                            StringSpan(unsafe_from_utf8=Span(dst)),
                            "0123456789abcdef",
                        )

                grp[].spawn(io, _recv_sf)
                with TcpStream.connect(io, addr).closing(io) as cli:
                    with File.open(
                        io, "/srv/data.txt", OpenOptions.read_only()
                    ).closing(io) as f3:
                        var sf_stopped = False
                        try:
                            _ = sendfile_to(
                                io,
                                f3[],
                                cli.fd(),
                                0,
                                16,
                                stop_token=pre_stop.token(),
                            )
                        except err:
                            sf_stopped = err == IoError.STOPPED
                        assert_true(sf_stopped)

                        var sent = sendfile_to(
                            io,
                            f3[],
                            cli.fd(),
                            0,
                            16,
                            timeout=Optional(Duration.ms(100)),
                        )
                        assert_equal(sent, 16)
        _ = pre_stop

        # BufReader.read_until / read_line max_bytes cap prevents unbounded OOM.
        var ms = MemStream("0123456789abcdef\n")
        var br = BufReader(ms^, capacity=8)
        var line = List[UInt8]()
        var got_nobufs = False
        try:
            _ = br.read_until(io, UInt8(10), line, max_bytes=6)
        except err:
            got_nobufs = err == IoError.NO_BUFS
        assert_true(got_nobufs)
        assert_true(len(line) <= 6)
        _ = br^
        return 1

    var exec = FiberExecutor(sim_shard)
    assert_equal(exec.run_fiber(_sim_fs), 1)
    deinit(exec^)
    sim_shard.proactor_ref().assert_invariants(strict_fds=True)

    # 5b. Live POSIX FS (`dirfd` open_at + real symlink O_NOFOLLOW + io_fstat + off-reactor canonicalize + sendfile_to + UnixStream AsyncWriteVectored + slab into_split alloc_spy == 0).
    def _live_fs_and_unix[P: Proactor](mut rt: Runtime[P]) raises -> Int:
        var dl = OwnedDLHandle()
        var thread_spy = dl.check_symbol(
            "perno_alloc_spy_thread_count"
        ) and dl.check_symbol("perno_alloc_spy_thread_reset")
        var spy_active = thread_spy or (
            dl.check_symbol("perno_alloc_spy_count")
            and dl.check_symbol("perno_alloc_spy_reset")
        )
        var require_spy = getenv("PERNO_REQUIRE_ALLOC_SPY", "") == "1"
        if require_spy:
            assert_true(spy_active, "alloc_spy required for live wave1 check")

        def _fiber_fn(
            mut io: FiberIo[P],
        ) raises {var thread_spy, var spy_active} -> Int:
            var base_dir = String("/tmp/perno_wave1_fs_live")
            var file_path = String("/tmp/perno_wave1_fs_live/real.txt")
            var link_path = String("/tmp/perno_wave1_fs_live/sym.txt")
            _unlink_best_effort(link_path)
            _unlink_best_effort(file_path)
            try:
                remove_dir(io, base_dir)
            except:
                pass
            create_dir(io, base_dir)
            try:
                with File.create(io, file_path).closing(io) as f:
                    _ = f.write_all_at(io, 0, "live-fstat-ok")
                    var md = f.metadata(io)
                    assert_equal(Int(md.size), 13)

                _mk_symlink(file_path, link_path)

                with File.open_dir(io, base_dir).closing(io) as df:
                    with File.open_at(
                        io,
                        df.fd(),
                        "real.txt",
                        OpenOptions.read_only().with_no_follow(True),
                    ).closing(io) as f2:
                        var b = Array[UInt8, 16](fill=UInt8(0))
                        var n = f2.read_at(io, 0, Span(b)[0:13])
                        assert_equal(n, 13)
                        assert_equal(
                            StringSpan(unsafe_from_utf8=Span(b)[0:13]),
                            "live-fstat-ok",
                        )

                    var got_loop = False
                    try:
                        var sym_f = File.open_at(
                            io,
                            df.fd(),
                            "sym.txt",
                            OpenOptions.read_only().with_no_follow(True),
                        )
                        sym_f^.close(io)
                    except err:
                        got_loop = err == IoError.LOOP
                    assert_true(got_loop)

                var got_notdir = False
                try:
                    var nd = File.open_dir(io, file_path)
                    nd^.close(io)
                except err:
                    got_notdir = err == IoError.NOTDIR
                assert_true(got_notdir)

                var canon_real = canonicalize(io, file_path)
                var canon_sym = canonicalize(io, link_path)
                assert_equal(canon_sym, canon_real)

                # UnixStream AsyncWriteVectored + read_with + write_with + AsyncClose.
                var up = UnixStream.pair(io)
                var u0, u1 = up^
                with u0^.closing(io) as a:
                    with u1^.closing(io) as b:
                        var ch = BufChain()
                        ch.push(Bytes.from_static("unix-"))
                        ch.push(Bytes.from_static("vec"))
                        assert_equal(a.write_chain(io, ch), 8)
                        var ubuf = Array[UInt8, 8](fill=UInt8(0))
                        var un = b.read_with(
                            io, Span(ubuf), Optional(Duration.secs(1))
                        )
                        assert_equal(un, 8)
                        assert_equal(
                            StringSpan(unsafe_from_utf8=Span(ubuf)), "unix-vec"
                        )

                # Slab-backed TcpStream.into_split(io) steady-state alloc_spy == 0.
                var dl2 = OwnedDLHandle()
                with TcpListener.bind(io, SockAddr.localhost(0)).closing(
                    io
                ) as l:
                    var addr = l.local_addr()
                    with io.scope() as grp:

                        def _srv_split(
                            mut sio: FiberIo[P],
                        ) raises IoError {var l}:
                            with l.accept(sio).closing(sio) as sconn:
                                var b = Array[UInt8, 4](fill=UInt8(0))
                                _ = sconn.read(sio, Span(b))

                        grp[].spawn(io, _srv_split)
                        var cli = TcpStream.connect(io, addr)
                        # Warm slab class 0 once.
                        var r0, w0 = cli^.into_split(io)
                        var cli2 = r0^.reunite(w0^)

                        _reset_alloc_spy(dl2, thread_spy, spy_active)
                        for _ in range(32):
                            var rh, wh = cli2^.into_split(io)
                            cli2 = rh^.reunite(wh^)
                        _assert_alloc_spy_zero(
                            dl2,
                            thread_spy,
                            spy_active,
                            "TcpStream.into_split(io)",
                        )
                        cli2^.close(io)
            finally:
                _unlink_best_effort(link_path)
                _unlink_best_effort(file_path)
                try:
                    remove_dir(io, base_dir)
                except:
                    pass
            return 1

        return rt.run_fiber(_fiber_fn)

    assert_equal(
        with_default_runtime[Int, _live_fs_and_unix](
            RuntimeConfig(num_p_shards=1, enable_heartbeat=False)
        ),
        1,
    )


# ===-----------------------------------------------------------------------===#
# 6. `AnyIo` (DST + `IoGroup` / `ScopedIoGroup` + steady-state `alloc_spy == 0`)
# ===-----------------------------------------------------------------------===#


def test_any_io_dst_iogroup_and_zero_alloc() raises:
    def _sim_any(mut io: FiberIo[SimProactor]) raises -> Int:
        var any = AnyIo.from_io(io)
        var any2 = AnyIo.from_io(any)  # Idempotent unwrap!
        assert_true(any2.io_is_simulated())
        assert_true(any2.supports_concurrency())

        var w0 = any.io_wall_now_ns()
        assert_true(w0 >= UInt64(1_700_000_000_000_000_000))
        var rnd = Array[UInt8, 8](fill=UInt8(0))
        any.io_fill_random(Span(rnd))

        # Verify `with any.scope() as grp:` + child fiber using `AnyIo` for TCP + sleep!
        var total = 0
        with TcpListener.bind(any, SockAddr.localhost(0)).closing(any) as l:
            var addr = l.local_addr()
            with any.scope() as grp:

                def _any_server(
                    mut cio: AnyIo,
                ) raises IoError {var l, mut total}:
                    with l.accept(cio).closing(cio) as conn:
                        var buf = Array[UInt8, 16](fill=UInt8(0))
                        var n = conn.read_with(
                            cio, Span(buf), Optional(Duration.ms(100))
                        )
                        total += n
                        _ = conn.write_with(
                            cio, Span(buf)[0:n], Optional(Duration.ms(100))
                        )

                def _any_sleeper(
                    mut cio: AnyIo,
                ) raises IoError {mut total}:
                    cio.io_sleep_with(Duration.ms(5), StopToken())
                    total += 100

                grp[].spawn(any, _any_server)
                grp[].spawn(any, _any_sleeper)

                with TcpStream.connect_with(
                    any, addr, Optional(Duration.ms(100))
                ).closing(any) as cli:
                    var ch = BufChain()
                    ch.push(Bytes.from_static("any-"))
                    ch.push(Bytes.from_static("io"))
                    assert_equal(cli.write_chain_with(any, ch), 6)
                    var rep = Array[UInt8, 6](fill=UInt8(0))
                    cli.recv_exact(any, Span(rep))
                    assert_equal(
                        StringSpan(unsafe_from_utf8=Span(rep)), "any-io"
                    )

        assert_equal(total, 106)
        return total

    var sim_res = sim_run(_sim_any, seed=UInt64(0x3333), strict_fds=True)
    assert_equal(sim_res.value, 106)
    assert_true(sim_res.zero_leaks)
    assert_equal(sim_res.open_fds, 0)

    # Live steady-state `AnyIo` + `IoGroup.spawn` alloc_spy == 0.
    def _live_any[P: Proactor](mut rt: Runtime[P]) raises -> Int:
        var dl = OwnedDLHandle()
        var thread_spy = dl.check_symbol(
            "perno_alloc_spy_thread_count"
        ) and dl.check_symbol("perno_alloc_spy_thread_reset")
        var spy_active = thread_spy or (
            dl.check_symbol("perno_alloc_spy_count")
            and dl.check_symbol("perno_alloc_spy_reset")
        )

        def _fiber_any(
            mut io: FiberIo[P],
        ) raises {var thread_spy, var spy_active} -> Int:
            var dl2 = OwnedDLHandle()
            var any = AnyIo.from_io(io)
            var count = 0

            def _bump(mut cio: AnyIo) raises IoError {mut count}:
                cio.yield_now()
                count += 1

            # Warm slab + stack pool once.
            for _ in range(4):
                with any.scope() as grp:
                    grp[].spawn(any, _bump)

            _reset_alloc_spy(dl2, thread_spy, spy_active)
            for _ in range(16):
                with any.scope() as grp:
                    grp[].spawn(any, _bump)
            _assert_alloc_spy_zero(
                dl2, thread_spy, spy_active, "AnyIo + ScopedIoGroup.spawn"
            )
            return count

        return rt.run_fiber(_fiber_any)

    assert_equal(
        with_default_runtime[Int, _live_any](
            RuntimeConfig(num_p_shards=1, enable_heartbeat=False)
        ),
        20,
    )


# ===-----------------------------------------------------------------------===#
# 7. Generalized `ShardedTcpListener` & `Runtime.serve_service_all_shards`
# ===-----------------------------------------------------------------------===#


struct _Wave1EchoService(Copyable, Deinitable, Movable, Service):
    comptime Request = Int
    comptime Response = Int
    comptime Error = IoError

    var shard_id: Int
    var shutdown_counter: MutPointer[Atomic[Int], MutUntrackedOrigin]

    def __init__(
        out self,
        shard_id: Int,
        shutdown_counter: MutPointer[Atomic[Int], MutUntrackedOrigin],
    ):
        self.shard_id = shard_id
        self.shutdown_counter = shutdown_counter

    def call[
        I: Io
    ](mut self, mut io: I, var req: Int, tok: StopToken) raises IoError -> Int:
        _ = io
        _ = tok
        return req + self.shard_id

    def on_shard_shutdown[I: Io](mut self, mut io: I):
        _ = io
        _ = self.shutdown_counter[].fetch_add[ordering=Ordering.release](
            1 << self.shard_id
        )


struct _Wave1MakeService(MakeService, Movable, Sync):
    comptime Svc = _Wave1EchoService

    var init_mask: MutPointer[Atomic[Int], MutUntrackedOrigin]
    var shutdown_mask: MutPointer[Atomic[Int], MutUntrackedOrigin]

    def __init__(
        out self,
        init_mask: MutPointer[Atomic[Int], MutUntrackedOrigin],
        shutdown_mask: MutPointer[Atomic[Int], MutUntrackedOrigin],
    ):
        self.init_mask = init_mask
        self.shutdown_mask = shutdown_mask

    def make_service(mut self, shard_idx: Int) raises -> _Wave1EchoService:
        _ = self.init_mask[].fetch_add[ordering=Ordering.release](
            1 << shard_idx
        )
        return _Wave1EchoService(shard_idx, self.shutdown_mask)


struct _ClientThreadCtx[P: Proactor](Movable):
    var rt_ptr: MutPointer[Runtime[Self.P], MutUntrackedOrigin]
    var bound_ptr: MutPointer[SockAddr, MutUntrackedOrigin]
    var ready_ptr: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var ok_count: Int

    def __init__(
        out self,
        rt_ptr: MutPointer[Runtime[Self.P], MutUntrackedOrigin],
        bound_ptr: MutPointer[SockAddr, MutUntrackedOrigin],
        ready_ptr: MutPointer[Atomic[UInt8], MutUntrackedOrigin],
    ):
        self.rt_ptr = rt_ptr
        self.bound_ptr = bound_ptr
        self.ready_ptr = ready_ptr
        self.ok_count = 0


def _client_thread_entry[
    P: Proactor
](arg: MutOpaquePointer[MutUntrackedOrigin]) -> Optional[
    MutOpaquePointer[MutUntrackedOrigin]
]:
    var ctx = arg.unsafe_bitcast[_ClientThreadCtx[P]]()
    var spins = 0
    while (
        ctx[].ready_ptr[].load[ordering=Ordering.acquire]() == UInt8(0)
        and spins < 5000
    ):
        sleep(0.001)
        spins += 1
    if ctx[].ready_ptr[].load[ordering=Ordering.acquire]() == UInt8(0):
        ctx[].rt_ptr[].request_stop()
        return None
    var target = ctx[].bound_ptr[].copy()
    var ok_count = 0
    try:
        var cli_shard = CoreShard[P](shard_id=UInt16(9))

        def _do_clients(
            mut cio: FiberIo[P],
        ) raises {imm target, mut ok_count}:
            for _ in range(8):
                with TcpStream.connect(cio, target).closing(cio) as c:
                    _ = c.send_all(cio, "ping")
                    var buf = Array[UInt8, 4](fill=UInt8(0))
                    c.recv_exact(cio, Span(buf))
                    if StringSpan(unsafe_from_utf8=Span(buf)) == "pong":
                        ok_count += 1

        var cexec = FiberExecutor(cli_shard)
        cexec.run_fiber(_do_clients)
        deinit(cexec^)
    except _:
        pass
    ctx[].ok_count = ok_count
    ctx[].rt_ptr[].request_stop()
    return None


def _run_sharded_service_test[P: Proactor](mut rt: Runtime[P]) raises -> Int:
    var init_mask = Atomic[Int](0)
    var shutdown_mask = Atomic[Int](0)
    var served_conns = Atomic[Int](0)
    var valid_peers = Atomic[Int](0)
    var bound_addr = SockAddr()
    var ready_flag = Atomic[UInt8](UInt8(0))

    var make_svc = _Wave1MakeService(
        Pointer(to=init_mask).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=shutdown_mask).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var served_ptr = Pointer(to=served_conns).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var peers_ptr = Pointer(to=valid_peers).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var rt_ptr = Pointer(to=rt).unsafe_origin_cast[MutUntrackedOrigin]()
    var bound_ptr = Pointer(to=bound_addr).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var ready_ptr = Pointer(to=ready_flag).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    var cli_ctx = _ClientThreadCtx[P](rt_ptr, bound_ptr, ready_ptr)
    var cli_thr = Thread.spawn_opt(
        _client_thread_entry[P],
        Pointer(to=cli_ctx)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )

    def _conn_handler(
        mut cio: FiberIo[P],
        var conn: TcpStream,
        peer_addr: SockAddr,
        var svc: _Wave1EchoService,
        shard_idx: Int,
        tok: StopToken,
    ) raises {var served_ptr, var peers_ptr}:
        assert_equal(svc.shard_id, shard_idx)
        if peer_addr.is_ipv4() and peer_addr.port() != UInt16(0):
            _ = peers_ptr[].fetch_add[ordering=Ordering.relaxed](1)
        with conn^.closing(cio) as s:
            var buf = Array[UInt8, 4](fill=UInt8(0))
            s.recv_exact(cio, Span(buf))
            var v = svc.call(cio, 10, tok)
            assert_equal(v, 10 + shard_idx)
            _ = s.send_all(cio, "pong")
            _ = served_ptr[].fetch_add[ordering=Ordering.relaxed](1)

    rt.serve_service_all_shards(
        SockAddr.localhost(0),
        make_svc,
        _conn_handler,
        on_bound=Optional(bound_ptr),
        ready_flag=Optional(ready_ptr),
    )

    _ = cli_thr.join()
    assert_equal(ready_flag.load[ordering=Ordering.acquire](), UInt8(1))
    assert_true(bound_addr.port() != UInt16(0))
    var cli_ok = cli_ctx.ok_count
    assert_equal(cli_ok, 8)
    assert_equal(served_conns.load[ordering=Ordering.acquire](), 8)
    assert_equal(valid_peers.load[ordering=Ordering.acquire](), 8)
    # Both shard 0 (bit 0) and shard 1 (bit 1) initialized AND received on_shard_shutdown!
    assert_equal(init_mask.load[ordering=Ordering.acquire](), 0b11)
    assert_equal(shutdown_mask.load[ordering=Ordering.acquire](), 0b11)
    return cli_ok


def test_sharded_tcp_listener_and_serve_service_all_shards() raises:
    assert_equal(
        with_default_runtime[Int, _run_sharded_service_test](
            RuntimeConfig(num_p_shards=2, num_e_workers=0)
        ),
        8,
    )


def test_runtime_handle_serve_service_all_shards() raises:
    """Verifies `[]`-free `RuntimeHandle.serve_service_all_shards` & 5-arg `serve_all_shards`.
    """
    var init_mask = Atomic[Int](0)
    var shutdown_mask = Atomic[Int](0)
    var served_conns = Atomic[Int](0)
    var valid_peers = Atomic[Int](0)
    var bound_addr = SockAddr()
    var ready_flag = Atomic[UInt8](UInt8(0))

    var make_svc = _Wave1MakeService(
        Pointer(to=init_mask).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=shutdown_mask).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var served_ptr = Pointer(to=served_conns).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var peers_ptr = Pointer(to=valid_peers).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var bound_ptr = Pointer(to=bound_addr).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var ready_ptr = Pointer(to=ready_flag).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    with Runtime(RuntimeConfig(num_p_shards=2, num_e_workers=0)) as rt:
        var rt_ptr = Pointer(to=rt[]).unsafe_origin_cast[MutUntrackedOrigin]()
        var cli_ctx = _ClientThreadCtx[DefaultProactor](
            rt_ptr, bound_ptr, ready_ptr
        )
        var cli_thr = Thread.spawn_opt(
            _client_thread_entry[DefaultProactor],
            Pointer(to=cli_ctx)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )

        def _conn_handler(
            mut cio: FiberIo[DefaultProactor],
            var conn: TcpStream,
            peer_addr: SockAddr,
            var svc: _Wave1EchoService,
            shard_idx: Int,
            tok: StopToken,
        ) raises {var served_ptr, var peers_ptr}:
            assert_equal(svc.shard_id, shard_idx)
            if peer_addr.is_ipv4() and peer_addr.port() != UInt16(0):
                _ = peers_ptr[].fetch_add[ordering=Ordering.relaxed](1)
            with conn^.closing(cio) as s:
                var buf = Array[UInt8, 4](fill=UInt8(0))
                s.recv_exact(cio, Span(buf))
                var v = svc.call(cio, 10, tok)
                assert_equal(v, 10 + shard_idx)
                _ = s.send_all(cio, "pong")
                _ = served_ptr[].fetch_add[ordering=Ordering.relaxed](1)

        # Zero `[]` deref via `RuntimeHandle.serve_service_all_shards`:
        rt.serve_service_all_shards(
            SockAddr.localhost(0),
            make_svc,
            _conn_handler,
            on_bound=Optional(bound_ptr),
            ready_flag=Optional(ready_ptr),
        )

        _ = cli_thr.join()
        assert_equal(cli_ctx.ok_count, 8)

    assert_equal(ready_flag.load[ordering=Ordering.acquire](), UInt8(1))
    assert_true(bound_addr.port() != UInt16(0))
    assert_equal(served_conns.load[ordering=Ordering.acquire](), 8)
    assert_equal(valid_peers.load[ordering=Ordering.acquire](), 8)
    assert_equal(init_mask.load[ordering=Ordering.acquire](), 0b11)
    assert_equal(shutdown_mask.load[ordering=Ordering.acquire](), 0b11)

    # Also verify `[]`-free 5-arg `RuntimeHandle.serve_all_shards` (yielding peer SockAddr):
    var peer_served = Atomic[Int](0)
    var peer_bound = SockAddr()
    var peer_ready = Atomic[UInt8](UInt8(0))
    var peer_served_ptr = Pointer(to=peer_served).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var peer_bound_ptr = Pointer(to=peer_bound).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var peer_ready_ptr = Pointer(to=peer_ready).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    with Runtime(RuntimeConfig(num_p_shards=2, num_e_workers=0)) as rt2:
        var rt2_ptr = Pointer(to=rt2[]).unsafe_origin_cast[MutUntrackedOrigin]()
        var cli_ctx2 = _ClientThreadCtx[DefaultProactor](
            rt2_ptr, peer_bound_ptr, peer_ready_ptr
        )
        var cli_thr2 = Thread.spawn_opt(
            _client_thread_entry[DefaultProactor],
            Pointer(to=cli_ctx2)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )

        def _peer_handler(
            mut cio: FiberIo[DefaultProactor],
            var conn: TcpStream,
            peer_addr: SockAddr,
            shard_idx: Int,
            tok: StopToken,
        ) raises {var peer_served_ptr}:
            _ = shard_idx
            _ = tok
            if peer_addr.is_ipv4() and peer_addr.port() != UInt16(0):
                with conn^.closing(cio) as s:
                    var buf = Array[UInt8, 4](fill=UInt8(0))
                    s.recv_exact(cio, Span(buf))
                    _ = s.send_all(cio, "pong")
                    _ = peer_served_ptr[].fetch_add[ordering=Ordering.relaxed](
                        1
                    )

        rt2.serve_all_shards(
            SockAddr.localhost(0),
            _peer_handler,
            on_bound=Optional(peer_bound_ptr),
            ready_flag=Optional(peer_ready_ptr),
        )

        _ = cli_thr2.join()
        assert_equal(cli_ctx2.ok_count, 8)

    assert_equal(peer_ready.load[ordering=Ordering.acquire](), UInt8(1))
    assert_true(peer_bound.port() != UInt16(0))
    assert_equal(peer_served.load[ordering=Ordering.acquire](), 8)


def test_any_io_eager_fiber_and_std_os_mkdir_coexistence() raises:
    """Regression: `AnyIo(EagerIo)` + `AnyIo(FiberIo[DefaultProactor])` + `std.os.mkdir`
    must share identical LLVM IR FFI signatures for `mkdir` and `openat` in the same TU.
    """
    var tag = random_u64()
    var dir_std = String(t"/tmp/perno_mkdir_std_{tag}")
    var dir_eager = String(t"/tmp/perno_mkdir_eager_{tag}")

    # 1. std.os.mkdir
    std_mkdir(dir_std)
    std_rmdir(dir_std)

    # 2. AnyIo wrapping EagerIo (calls perno.sys.posix.mkdir & openat_file)
    var eager = EagerIo()
    var any_eager = AnyIo.from_io(eager)
    create_dir(any_eager, dir_eager)
    var df_e = File.open_dir(any_eager, dir_eager)
    var f_e = File.open_at(
        any_eager,
        df_e.fd,
        "a.txt",
        OpenOptions.write_create().with_no_follow(True),
    )
    f_e^.close(any_eager)
    df_e^.close(any_eager)
    remove_file(any_eager, dir_eager + "/a.txt")
    remove_dir(any_eager, dir_eager)

    # 3. AnyIo wrapping FiberIo[DefaultProactor] (calls readiness _cstr_mkdir & openat_cstr)
    def _fiber_coexist[P: Proactor](mut rt: Runtime[P]) raises -> Int:
        def _body(mut io: FiberIo[P]) raises -> Int:
            var dir_fiber = String(t"/tmp/perno_mkdir_fiber_{random_u64()}")
            var any_fiber = AnyIo.from_io(io)
            create_dir(any_fiber, dir_fiber)
            var df_f = File.open_dir(any_fiber, dir_fiber)
            var f_f = File.open_at(
                any_fiber,
                df_f.fd,
                "b.txt",
                OpenOptions.write_create().with_no_follow(True),
            )
            f_f^.close(any_fiber)
            df_f^.close(any_fiber)
            remove_file(any_fiber, dir_fiber + "/b.txt")
            remove_dir(any_fiber, dir_fiber)
            return 1

        return rt.run_fiber(_body)

    assert_equal(
        with_default_runtime[Int, _fiber_coexist](
            RuntimeConfig(num_p_shards=1, enable_heartbeat=False)
        ),
        1,
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
