"""Tests for Phase 3 Step 3B-3 (`P3-M4d`: Gaps `2.3`, `11.4`, `11.8`).

Verifies:
1. Unix `SCM_RIGHTS` FD passing (`UnixStream.send_fd`, `send_fds`, `try_send_fd`,
   `recv_fd`, `recv_fd_with_tag`, `recv_fds`, `try_recv_fd`) over `UnixStream.pair`
   and `UnixListener`/`UnixStream.connect` (including parked fiber `EAGAIN` wakeup,
   multi-FD passing, reading/writing via received pipe & file FDs, zero FD leaks,
   and `alloc_spy == 0` under `PERNO_REQUIRE_ALLOC_SPY=1`).
2. `[]`-free forwarding views (`FileHandle`, `UnixStreamHandle`, `UnixListenerHandle`,
   `PipeHandle`) + legacy `h[].*` compatibility + concrete `Int32` FDs (`11.4`, `11.8`).
"""

from std.collections import Array, List
from std.ffi import OwnedDLHandle, c_int, c_size_t, c_uint
from std.memory import MutPointer, Pointer
from std.os import getenv, remove
from std.os.path import exists
from std.sys import CompilationTarget, inlined_assembly, size_of
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from perno.core.duration import Duration
from perno.core.error import IoError
from perno.fiber.executor import FiberExecutor, FiberIo
from perno.io import (
    AsyncPipe,
    ClosingFile,
    ClosingPipe,
    ClosingUnixListener,
    ClosingUnixStream,
    File,
    FileHandle,
    Io,
    OpenOptions,
    PipeHandle,
    ProactorIo,
    ReadHalfHandle,
    SockAddr,
    TcpListener,
    TcpStream,
    UnixListener,
    UnixListenerHandle,
    UnixStream,
    UnixStreamHandle,
    WriteHalfHandle,
    remove_file,
)
from perno.proactor import DefaultProactor
from perno.proactor.linux_epoll import EpollProactor
from perno.proactor.linux_uring import IoUringProactor
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.sim import SimProactor
from perno.proactor.traits import Proactor
from perno.sched.worker import CoreShard
from perno.sys.posix import getpid
from perno.sys.socket import (
    SCM_RIGHTS,
    SOL_SOCKET,
    cmsg_data,
    cmsg_firsthdr,
    cmsg_len,
    cmsg_space,
    fcntl,
    iovec,
    make_cmsghdr,
    msghdr,
    msghdr_linux,
    msghdr_macos,
    sendmsg as sys_sendmsg,
)
from tests.support.alloc_spy_guard import assert_alloc_spy_required


comptime _F_GETFD: c_int = 1


struct _GlobalAllocSpy(Deinitable, not Movable):
    var active: Bool
    var thread_spy: Bool
    var _dl: Optional[OwnedDLHandle]

    def __init__(out self) raises:
        var require_spy = getenv("PERNO_REQUIRE_ALLOC_SPY", "") == "1"
        var preload_set = (
            getenv("DYLD_INSERT_LIBRARIES", "") != ""
            or getenv("LD_PRELOAD", "") != ""
        )
        if not require_spy and not preload_set:
            self.active = False
            self.thread_spy = False
            self._dl = None
            return
        var dl = OwnedDLHandle()
        var has_thread = dl.check_symbol(
            "perno_alloc_spy_thread_count"
        ) and dl.check_symbol("perno_alloc_spy_thread_reset")
        var has_global = dl.check_symbol(
            "perno_alloc_spy_count"
        ) and dl.check_symbol("perno_alloc_spy_reset")
        var spy_active = has_thread or has_global
        assert_alloc_spy_required(spy_active)
        self.active = spy_active
        self.thread_spy = has_thread
        self._dl = Optional(dl^)

    def reset(self) raises:
        if self.active:
            var f = (
                self._dl.value()
                .get_function[NoneType](
                    "perno_alloc_spy_thread_reset"
                ) if self.thread_spy else self._dl.value()
                .get_function[NoneType]("perno_alloc_spy_reset")
            )
            f()

    def count(self) raises -> UInt64:
        if not self.active:
            return UInt64(0)
        var f = (
            self._dl.value()
            .get_function[UInt64](
                "perno_alloc_spy_thread_count"
            ) if self.thread_spy else self._dl.value()
            .get_function[UInt64]("perno_alloc_spy_count")
        )
        return f()


def _count_open_fds(limit: Int = 256) -> Int:
    var count = 0
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        for fd in range(limit):
            if fcntl(c_int(fd), _F_GETFD, 0) >= 0:
                count += 1
    return count


def _verify_zero_leaks[
    P: Proactor
](proactor_ptr: MutPointer[P, MutUntrackedOrigin]) -> Bool:
    comptime match P:
        case == SimProactor:
            return proactor_ptr.unsafe_bitcast[
                SimProactor
            ]()[].verify_zero_leaks()
        case == KqueueProactor:
            return proactor_ptr.unsafe_bitcast[
                KqueueProactor
            ]()[].verify_zero_leaks()
        case == EpollProactor:
            return proactor_ptr.unsafe_bitcast[
                EpollProactor
            ]()[].verify_zero_leaks()
        case == IoUringProactor:
            return proactor_ptr.unsafe_bitcast[
                IoUringProactor
            ]()[].verify_zero_leaks()
        case _:
            return True


def test_unix_scm_rights_pipe_and_file_zero_alloc_no_leak() raises:
    """Gap 2.3: `UnixStream.send_fd`/`recv_fd` (`SCM_RIGHTS`) round-trip across pipe & file FDs (`alloc_spy == 0`, 0 FD leaks).
    """
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return

    var spy = _GlobalAllocSpy()
    var spy_ptr = (
        Pointer(to=spy).as_imm().unsafe_origin_cast[ImmUntrackedOrigin]()
    )
    var fds_before = _count_open_fds()
    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    comptime if CompilationTarget.is_linux():
        shard.proactor_ptr().unsafe_bitcast[
            IoUringProactor
        ]()[].ensure_shard_initialized()
    var fds_with_shard_before = _count_open_fds()
    var exec = FiberExecutor(shard)
    var tmp_path = String("/tmp/perno_scm_rights_") + String(Int(getpid()))

    def _entry(
        mut io: FiberIo[DefaultProactor],
    ) raises {imm spy_ptr, imm tmp_path} -> Int:
        var u0, u1 = UnixStream.pair(io)
        with u0^.closing(io) as sender:
            with u1^.closing(io) as receiver:
                # 1. Warmup SCM_RIGHTS round-trip with an AsyncPipe write end
                var rp_w, wp_w = AsyncPipe.pair(io)
                with rp_w^.closing(io) as r_pipe:
                    with wp_w^.closing(io) as w_pipe:
                        sender.send_fd(io, w_pipe.fd(), tag=UInt8(7))
                    var rx_res = receiver.recv_fd_with_tag(io)
                    assert_equal(rx_res[1], UInt8(7))
                    with AsyncPipe(rx_res[0]).closing(io) as passed_w:
                        _ = passed_w.write_all(io, StringSpan("warmup-scm"))
                    var rbuf = Array[UInt8, 16](fill=UInt8(0))
                    var rn = r_pipe.read(io, Span(rbuf))
                    assert_equal(
                        StringSpan(unsafe_from_utf8=Span(rbuf)[0:rn]),
                        "warmup-scm",
                    )

                # 2. Steady-state parked-receiver `EAGAIN` wakeup + `alloc_spy == 0`
                # Warm up `io.scope()` / `StackPool` / `TimingWheel` / `AsyncPipe` slots first.
                with io.scope() as warmup_grp:

                    def _noop_fiber(
                        mut cio: FiberIo[DefaultProactor], arg: Int
                    ) raises IoError:
                        _ = arg
                        cio.sleep(Duration.ms(1))

                    warmup_grp[].spawn(io, 0, _noop_fiber)
                    warmup_grp[].join_all_raising(io)

                with io.scope() as grp:
                    var r_fd_ptr = Pointer(to=receiver).unsafe_origin_cast[
                        MutUntrackedOrigin
                    ]()
                    var rp2, wp2 = AsyncPipe.pair(io)
                    with rp2^.closing(io) as r2:
                        with wp2^.closing(io) as w2:
                            # Warm `r2`/`w2` slots in ReadinessAdapter
                            _ = w2.write_all(io, StringSpan("W"))
                            var wtmp = Array[UInt8, 4](fill=UInt8(0))
                            _ = r2.read(io, Span(wtmp))

                            var ctx: Array[Int32, 2] = [sender.fd(), w2.fd()]
                            var ctx_ptr = ctx.unsafe_ptr().unsafe_origin_cast[
                                MutUntrackedOrigin
                            ]()

                            def _delayed_sender(
                                mut cio: FiberIo[DefaultProactor],
                                p: MutPointer[Int32, MutUntrackedOrigin],
                            ) raises IoError:
                                var s = UnixStream(p[unsafe_offset=0])
                                var pass_fd = p[unsafe_offset=1]
                                # Give receiver fiber time to park on `recv_fd` (`EAGAIN` -> readiness wait)
                                cio.sleep(Duration.ms(10))
                                s.send_fd(cio, pass_fd, tag=UInt8(42))

                            grp[].spawn(io, ctx_ptr, _delayed_sender)
                            spy_ptr[].reset()
                            var got_pair = r_fd_ptr[].recv_fd_with_tag(io)
                            var allocs = spy_ptr[].count()
                            assert_equal(allocs, UInt64(0))
                            assert_equal(got_pair[1], UInt8(42))
                            with AsyncPipe(got_pair[0]).closing(io) as recv_w:
                                _ = recv_w.write_all(io, StringSpan("HELLO"))
                            var ack = Array[UInt8, 8](fill=UInt8(0))
                            var n = r2.read(io, Span(ack))
                            assert_equal(n, 5)
                            assert_equal(ack[0], UInt8(ord("H")))
                            grp[].join_all_raising(io)
                            deinit(ctx^)

                # 3. Pass an open File FD via `send_fds` / `recv_fds` (multi-FD + `try_*`)
                var rp3, wp3 = AsyncPipe.pair(io)
                with File.open_async(
                    io, tmp_path, OpenOptions.read_write_create()
                ).closing(io) as f_orig:
                    _ = f_orig.write_all_at(io, 0, StringSpan("file-via-scm"))
                    f_orig.sync_all(io, full_sync=False)
                    with rp3^.closing(io) as r3:
                        with wp3^.closing(io) as w3:
                            var out_arr: Array[Int32, 2] = [
                                f_orig.fd(),
                                w3.fd(),
                            ]
                            sender.send_fds(io, Span(out_arr), tag=UInt8(99))
                        var in_arr = Array[Int32, 2](fill=Int32(-1))
                        var mres = receiver.recv_fds(io, Span(in_arr))
                        assert_equal(mres[0], 2)
                        assert_equal(mres[1], UInt8(99))
                        with File(in_arr[0]).closing(io) as f_recv:
                            with AsyncPipe(in_arr[1]).closing(io) as w3_recv:
                                var fbuf = Array[UInt8, 12](fill=UInt8(0))
                                f_recv.read_exact_at(io, 0, Span(fbuf))
                                assert_equal(
                                    StringSpan(unsafe_from_utf8=Span(fbuf)),
                                    "file-via-scm",
                                )
                                _ = w3_recv.write_all(io, Span(fbuf))
                        var pbuf = Array[UInt8, 12](fill=UInt8(0))
                        var pn = r3.read(io, Span(pbuf))
                        assert_equal(
                            StringSpan(unsafe_from_utf8=Span(pbuf)[0:pn]),
                            "file-via-scm",
                        )

                # 4. Non-blocking `try_recv_fd` (empty -> None) and `try_send_fd`
                assert_false(Bool(receiver.try_recv_fd()))
                var rp4, wp4 = AsyncPipe.pair(io)
                with rp4^.closing(io) as r4:
                    with wp4^.closing(io) as w4:
                        assert_true(sender.try_send_fd(w4.fd(), tag=UInt8(5)))
                    var opt_fd = receiver.try_recv_fd()
                    assert_true(Bool(opt_fd))
                    var got_fd = opt_fd.value()
                    with AsyncPipe(got_fd).closing(io) as w4_recv:
                        _ = w4_recv.write_all(io, StringSpan("NB"))
                    var nbuf = Array[UInt8, 4](fill=UInt8(0))
                    var nn = r4.read(io, Span(nbuf))
                    assert_equal(
                        StringSpan(unsafe_from_utf8=Span(nbuf)[0:nn]), "NB"
                    )

        remove_file(io, tmp_path)
        return 1

    try:
        assert_equal(exec.run_fiber(_entry), 1)
    finally:
        if exists(tmp_path):
            try:
                remove(tmp_path)
            except:
                pass
    assert_true(_verify_zero_leaks(shard.proactor_ptr()))
    assert_equal(_count_open_fds(), fds_with_shard_before)
    _ = exec^
    _ = shard^
    assert_equal(_count_open_fds(), fds_before)
    _ = spy


def test_bracket_free_handles_unix_listener_file_pipe_and_legacy_deref() raises:
    """Gaps 11.4 & 11.8: `[]`-free `UnixListenerHandle`, `UnixStreamHandle`, `FileHandle`, `PipeHandle`, and `h[].*` compat.
    """
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return

    var pid = Int(getpid())
    var sock_path = String("/tmp/perno_m4d_unix_") + String(pid) + ".sock"
    var file_path = String("/tmp/perno_m4d_file_") + String(pid) + ".dat"
    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _entry(
        mut io: FiberIo[DefaultProactor],
    ) raises {imm sock_path, imm file_path} -> Int:
        # 1. `UnixListenerHandle` + `UnixStreamHandle` (`[]`-free + `[]` compat)
        with UnixListener.bind(io, sock_path).closing(io) as listener:
            var l_addr = listener.local_addr()
            assert_true(l_addr.is_unix())
            assert_equal(listener.fd(), listener[].fd)

            with io.scope() as grp:

                def _cli_task(
                    mut cio: FiberIo[DefaultProactor], var path: String
                ) raises IoError:
                    with UnixStream.connect(cio, path).closing(cio) as cli:
                        if cli.fd() != cli[].fd:
                            raise IoError.IO
                        var rp, wp = AsyncPipe.pair(cio)
                        with rp^.closing(cio) as r_h:
                            with wp^.closing(cio) as w_h:
                                # Pass read end to server via `UnixStreamHandle.send_fd`
                                cli.send_fd(cio, r_h.fd(), tag=UInt8(11))
                                # Write via `PipeHandle` (`[]`-free)
                                _ = w_h.write_all(cio, StringSpan("pipe-ok"))
                                w_h.shutdown_write(cio)
                            if r_h.fd() < Int32(0):
                                raise IoError.IO
                        var reply = Array[UInt8, 4](fill=UInt8(0))
                        cli.recv_exact(cio, Span(reply))
                        if reply[0] != UInt8(ord("O")) or reply[1] != UInt8(
                            ord("K")
                        ):
                            raise IoError.IO

                grp[].spawn(io, sock_path.copy(), _cli_task)
                with listener.accept(io).closing(io) as srv:
                    assert_equal(srv.fd(), srv[].fd)
                    var got = srv.recv_fd_with_tag(io)
                    assert_equal(got[1], UInt8(11))
                    with AsyncPipe(got[0]).closing(io) as rx_pipe:
                        var out = List[UInt8]()
                        var n = rx_pipe.read_to_end(io, out)
                        assert_equal(n, 7)
                        assert_equal(
                            StringSpan(unsafe_from_utf8=Span(out)), "pipe-ok"
                        )
                    _ = srv.send_all(io, StringSpan("OK!!"))
                grp[].join_all_raising(io)

        # 2. `FileHandle` (`[]`-free + `[]` compat)
        with File.open_async(
            io, file_path, OpenOptions.read_write_create()
        ).closing(io) as f:
            assert_equal(f.fd(), f[].fd)
            _ = f.write_all_at(io, 0, StringSpan("hello-file-handle"))
            f.sync_all(io, full_sync=False)
            assert_equal(f.size(io), Int64(17))
            assert_true(f.metadata(io).is_file())
            f.set_len(io, 5)
            assert_equal(f.size(io), Int64(5))
            var buf = Array[UInt8, 5](fill=UInt8(0))
            f.read_exact_at(io, 0, Span(buf))
            assert_equal(StringSpan(unsafe_from_utf8=Span(buf)), "hello")
            # Legacy `f[].*` still works cleanly
            var out2 = List[UInt8]()
            assert_equal(f[].read_to_end(io, out2), 5)

        remove_file(io, file_path)
        return 1

    try:
        assert_equal(exec.run_fiber(_entry), 1)
    finally:
        if exists(sock_path):
            try:
                remove(sock_path)
            except:
                pass
        if exists(file_path):
            try:
                remove(file_path)
            except:
                pass
    assert_true(_verify_zero_leaks(shard.proactor_ptr()))
    _ = exec^
    _ = shard^


def test_unix_scm_rights_sim_proactor_not_supported() raises:
    """`UnixStream.send_fd`/`recv_fd` reject `SimProactor` cleanly with `IoError.NOT_SUPPORTED`.
    """
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var pio = ProactorIo(shard)
    var s = UnixStream(Int32(0))
    var send_err = IoError.OK
    try:
        s.send_fd(pio, Int32(1))
    except err:
        send_err = err
    assert_equal(send_err, IoError.NOT_SUPPORTED)

    var recv_err = IoError.OK
    try:
        _ = s.recv_fd(pio)
    except err:
        recv_err = err
    assert_equal(recv_err, IoError.NOT_SUPPORTED)
    _ = s^
    _ = pio
    _ = shard^


def test_unix_scm_rights_overflow_and_ctrunc_zero_fd_leak() raises:
    """Gap 2.3: Overflow (`cap < count`) and kernel `MSG_CTRUNC` (`> 28` FDs) close every received FD and raise `IoError.NO_BUFS` with zero FD leaks.
    """
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return

    var fds_before = _count_open_fds()
    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    comptime if CompilationTarget.is_linux():
        shard.proactor_ptr().unsafe_bitcast[
            IoUringProactor
        ]()[].ensure_shard_initialized()
    var fds_with_shard_before = _count_open_fds()
    var exec = FiberExecutor(shard)

    def _entry(mut io: FiberIo[DefaultProactor]) raises -> Int:
        var u0, u1 = UnixStream.pair(io)
        with u0^.closing(io) as sender:
            with u1^.closing(io) as receiver:
                var rp, wp = AsyncPipe.pair(io)
                with rp^.closing(io) as _:
                    with wp^.closing(io) as w2:
                        # 1. `cap < count` via `recv_fd` (`cap = 1`, sent 3 FDs)
                        var three: Array[Int32, 3] = [w2.fd(), w2.fd(), w2.fd()]
                        sender.send_fds(io, Span(three), tag=UInt8(1))
                        var err1 = IoError.OK
                        try:
                            _ = receiver.recv_fd(io)
                        except err:
                            err1 = err
                        assert_equal(err1, IoError.NO_BUFS)

                        # 2. `cap < count` via `try_recv_fd` (`cap = 1`, sent 3 FDs)
                        sender.send_fds(io, Span(three), tag=UInt8(2))
                        var err2 = IoError.OK
                        try:
                            _ = receiver.try_recv_fd()
                        except err:
                            err2 = err
                        assert_equal(err2, IoError.NO_BUFS)

                        # 3. Kernel `MSG_CTRUNC`: send 32 FDs (> MAX_SCM_RIGHTS_FDS=28) using raw `sendmsg`
                        var payload: UInt8 = 3
                        var payload_ptr = (
                            Pointer(to=payload)
                            .unsafe_bitcast[NoneType]()
                            .unsafe_origin_cast[MutUntrackedOrigin]()
                        )
                        var iov = iovec(Optional(payload_ptr), c_size_t(1))
                        var iov_ptr = Pointer(to=iov).unsafe_origin_cast[
                            MutUntrackedOrigin
                        ]()
                        var big_ctrl = Array[UInt64, 32](fill=UInt64(0))
                        var big_ctrl_len = cmsg_space(32 * size_of[c_int]())
                        var big_ctrl_ptr = (
                            big_ctrl.unsafe_ptr()
                            .unsafe_bitcast[NoneType]()
                            .unsafe_origin_cast[MutUntrackedOrigin]()
                        )
                        var msg: msghdr
                        comptime if CompilationTarget.is_macos():
                            var m = msghdr_macos()
                            m.msg_iov = Optional(iov_ptr)
                            m.msg_iovlen = c_int(1)
                            m.msg_control = Optional(big_ctrl_ptr)
                            m.msg_controllen = c_uint(big_ctrl_len)
                            msg = rebind[msghdr](m).copy()
                        else:
                            var m = msghdr_linux()
                            m.msg_iov = Optional(iov_ptr)
                            m.msg_iovlen = c_size_t(1)
                            m.msg_control = Optional(big_ctrl_ptr)
                            m.msg_controllen = c_size_t(big_ctrl_len)
                            msg = rebind[msghdr](m).copy()
                        var msg_ptr = Pointer(to=msg).unsafe_origin_cast[
                            MutUntrackedOrigin
                        ]()
                        if case .some(cmsg) = cmsg_firsthdr(msg_ptr):
                            cmsg[] = make_cmsghdr(
                                cmsg_len(32 * size_of[c_int]()),
                                SOL_SOCKET,
                                SCM_RIGHTS,
                            )
                            var dptr = cmsg_data(cmsg).unsafe_bitcast[c_int]()
                            for k in range(32):
                                dptr[unsafe_offset=k] = c_int(w2.fd())
                        inlined_assembly[
                            "",
                            NoneType,
                            constraints="r,~{memory}",
                            has_side_effect=True,
                        ](payload_ptr)
                        inlined_assembly[
                            "",
                            NoneType,
                            constraints="r,~{memory}",
                            has_side_effect=True,
                        ](iov_ptr)
                        inlined_assembly[
                            "",
                            NoneType,
                            constraints="r,~{memory}",
                            has_side_effect=True,
                        ](big_ctrl_ptr)
                        var sent_big = sys_sendmsg(
                            c_int(sender.fd()), msg_ptr, 0
                        )
                        inlined_assembly[
                            "",
                            NoneType,
                            constraints="r,~{memory}",
                            has_side_effect=True,
                        ](big_ctrl_ptr)
                        inlined_assembly[
                            "",
                            NoneType,
                            constraints="r,~{memory}",
                            has_side_effect=True,
                        ](iov_ptr)
                        inlined_assembly[
                            "",
                            NoneType,
                            constraints="r,~{memory}",
                            has_side_effect=True,
                        ](payload_ptr)
                        deinit(msg^)
                        deinit(big_ctrl^)
                        deinit(iov^)
                        _ = payload
                        assert_true(sent_big > 0)

                        var out_buf = Array[Int32, 28](fill=Int32(-1))
                        var err3 = IoError.OK
                        try:
                            _ = receiver.recv_fds(io, Span(out_buf))
                        except err:
                            err3 = err
                        assert_equal(err3, IoError.NO_BUFS)
                        for k in range(28):
                            assert_equal(out_buf[k], Int32(-1))

        return 1

    assert_equal(exec.run_fiber(_entry), 1)
    assert_true(_verify_zero_leaks(shard.proactor_ptr()))
    assert_equal(_count_open_fds(), fds_with_shard_before)
    _ = exec^
    _ = shard^
    assert_equal(_count_open_fds(), fds_before)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
