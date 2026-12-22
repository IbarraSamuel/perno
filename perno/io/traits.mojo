"""Layer 5 monomorphized Zig-style `Io` capability trait, `EagerIo`, `ProactorIo`, `IoGroup`, and `IoSelect`.

Locked Decision 5 (LD-5):
  Zero ambient TLS. Every I/O operation receives `mut io: I` (where `I: Io`)
  explicitly in registers, with zero vtable dispatch.
"""

from std.atomic import Atomic
from std.builtin.rebind import downcast, rebind_var
from std.collections import Array, List
from std.ffi import c_int, c_size_t, c_ssize_t, c_uint, external_call
from std.memory import (
    Allocation,
    ImmOpaquePointer,
    ImmPointer,
    Layout,
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
    forget_deinit,
)
from std.sys import CompilationTarget, align_of, inlined_assembly, size_of

from perno.core.combinators import IoSelect as CoreIoSelect
from perno.core.combinators import (
    SelectValue,
    SleepSender,
    WithStopToken,
    WithTimeout,
)
from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    IntrusiveOpQueue,
    OpKind,
    OpStateCode,
    TimerNode,
    WorkerHandle,
)
from perno.core.linear import BufLease
from perno.core.stop import (
    OptionalStopSlot,
    StopAwareSender,
    StopSource,
    StopToken,
    StopTokenProvider,
)
from perno.core.traits import BufferRecycler, OperationState, Receiver, Sender
from perno.core.waker import WaitNode
from perno.mem.clock import WallClock
from perno.mem.slab import SlabAllocator, size_class_for_bytes
from perno.proactor import DefaultProactor
from perno.proactor.linux_epoll import EpollProactor
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.sim import SimProactor
from perno.proactor.traits import (
    BlockingWorkFn,
    Proactor,
    ProactorFileStat,
    ProactorStatBuf,
)
from perno.sched.worker import CoreShard
from perno.sys.arch import cpu_relax
from perno.sys.linux_uring import (
    IORING_CQE_BUFFER_SHIFT,
    IORING_CQE_F_BUFFER,
    IORING_CQE_F_MORE,
    IORING_CQE_F_NOTIF,
)
from perno.sys.posix import (
    CLOCK_MONOTONIC,
    clock_gettime_nsec_np,
    closedir,
    dirent_name,
    errno_val,
    fstat as posix_fstat,
    ftruncate,
    lstat,
    mkdir,
    opendir,
    readdir,
    realpath_buf,
    rename,
    rmdir,
    stat,
    stat_t,
    unlink,
)
from perno.sys.random import fill_random as _sys_fill_random
from perno.sys.socket import (
    AF_INET,
    AF_INET6,
    AF_UNIX,
    AT_REMOVEDIR,
    MSG_DONTWAIT,
    MSG_NOSIGNAL,
    POLLIN,
    POLLOUT,
    SO_ERROR,
    SOCK_CLOEXEC_LINUX,
    SOCK_DGRAM,
    SOCK_NONBLOCK_LINUX,
    SOCK_STREAM,
    SOL_SOCKET,
    accept,
    bind as sys_bind,
    close,
    connect,
    f_fullfsync,
    fsync,
    getpeername,
    getsockname,
    getsockopt,
    iovec,
    listen as sys_listen,
    make_sockaddr_in6,
    make_sockaddr_in_ipv4,
    msghdr,
    msghdr_linux,
    msghdr_macos,
    open_file,
    openat_file,
    pread,
    pwrite,
    readv,
    recv,
    recvmsg,
    send,
    sendmsg,
    set_ipv6_only,
    set_nonblocking,
    set_nosigpipe,
    set_reuseaddr,
    set_reuseport,
    set_tcp_nodelay,
    shutdown as sys_shutdown,
    sockaddr_in,
    sockaddr_in6,
    sockaddr_in6_port,
    sockaddr_in_port,
    sockaddr_storage,
    sockaddr_storage_family,
    socket as sys_socket,
    unlinkat_file,
    writev,
)


comptime DEFAULT_SPAWN_STACK_BYTES: Int = 65536

comptime IoSpawnEntryFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
) thin -> None


def _posix_tcp_bind(
    addr_storage: sockaddr_storage,
    addr_len: UInt32,
    reuse_port: Bool,
    backlog: Int32,
) raises IoError -> Tuple[Int32, sockaddr_storage, UInt32]:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var domain = sockaddr_storage_family(addr_storage)
        var sock_type = SOCK_STREAM
        comptime if CompilationTarget.is_linux():
            sock_type |= SOCK_NONBLOCK_LINUX | SOCK_CLOEXEC_LINUX
        var raw_fd = sys_socket(domain, sock_type, 0)
        if raw_fd < 0:
            raise IoError.from_errno(errno_val())
        if domain != AF_UNIX:
            _ = set_reuseaddr(raw_fd, True)
            if reuse_port:
                _ = set_reuseport(raw_fd, True)
            if domain == AF_INET6:
                _ = set_ipv6_only(raw_fd, True)
        comptime if CompilationTarget.is_macos():
            _ = set_nonblocking(raw_fd)
            _ = set_nosigpipe(raw_fd, True)
        if domain != AF_UNIX:
            _ = set_tcp_nodelay(raw_fd, True)

        var sa = addr_storage.copy()
        var rc_b = sys_bind(
            raw_fd,
            Pointer(to=sa).unsafe_bitcast[NoneType](),
            c_uint(addr_len),
        )
        _ = sa
        if rc_b != 0:
            var err = IoError.from_errno(errno_val())
            _ = close(raw_fd)
            raise err

        if sys_listen(raw_fd, c_int(backlog)) != 0:
            var err = IoError.from_errno(errno_val())
            _ = close(raw_fd)
            raise err

        var bound_sa = sockaddr_storage()
        var bound_len = c_uint(size_of[sockaddr_storage]())
        var g_rc = getsockname(
            raw_fd,
            Pointer(to=bound_sa).unsafe_bitcast[NoneType](),
            Pointer(to=bound_len),
        )
        if g_rc != 0:
            var err = IoError.from_errno(errno_val())
            _ = close(raw_fd)
            raise err
        return (
            Int32(raw_fd),
            bound_sa^,
            UInt32(bound_len),
        )
    else:
        raise IoError.NOT_SUPPORTED


def _posix_tcp_connect[
    I: Io
](
    mut io: I,
    addr_storage: sockaddr_storage,
    addr_len: UInt32,
) raises IoError -> Int32:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var domain = sockaddr_storage_family(addr_storage)
        var sock_type = SOCK_STREAM
        comptime if CompilationTarget.is_linux():
            sock_type |= SOCK_NONBLOCK_LINUX | SOCK_CLOEXEC_LINUX
        var raw_fd = sys_socket(domain, sock_type, 0)
        if raw_fd < 0:
            raise IoError.from_errno(errno_val())
        comptime if CompilationTarget.is_macos():
            _ = set_nonblocking(raw_fd)
            _ = set_nosigpipe(raw_fd, True)
        if domain != AF_UNIX:
            _ = set_tcp_nodelay(raw_fd, True)

        var typed_fd = Int32(raw_fd)
        var sa = addr_storage.copy()
        var addr_ptr = (
            Pointer(to=sa)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        try:
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](addr_ptr)
            io.io_connect(typed_fd, addr_ptr, addr_len)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](addr_ptr)
        except err:
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](addr_ptr)
            _ = sa
            try:
                io.io_close(typed_fd)
            except:
                _ = close(raw_fd)
            raise err
        _ = sa
        return typed_fd
    else:
        raise IoError.NOT_SUPPORTED


def _posix_tcp_connect_with[
    I: Io
](
    mut io: I,
    addr_storage: sockaddr_storage,
    addr_len: UInt32,
    timeout: Optional[Duration],
    stop_token: StopToken,
) raises IoError -> Int32:
    if stop_token.stop_requested():
        raise IoError.STOPPED
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var domain = sockaddr_storage_family(addr_storage)
        var sock_type = SOCK_STREAM
        comptime if CompilationTarget.is_linux():
            sock_type |= SOCK_NONBLOCK_LINUX | SOCK_CLOEXEC_LINUX
        var raw_fd = sys_socket(domain, sock_type, 0)
        if raw_fd < 0:
            raise IoError.from_errno(errno_val())
        comptime if CompilationTarget.is_macos():
            _ = set_nonblocking(raw_fd)
            _ = set_nosigpipe(raw_fd, True)
        if domain != AF_UNIX:
            _ = set_tcp_nodelay(raw_fd, True)

        var typed_fd = Int32(raw_fd)
        var sa = addr_storage.copy()
        var addr_ptr = (
            Pointer(to=sa)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        try:
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](addr_ptr)
            io.io_connect_with(
                typed_fd, addr_ptr, addr_len, timeout, stop_token
            )
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](addr_ptr)
        except err:
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](addr_ptr)
            _ = sa
            try:
                io.io_close(typed_fd)
            except:
                _ = close(raw_fd)
            raise err
        _ = sa
        return typed_fd
    else:
        raise IoError.NOT_SUPPORTED


def _posix_udp_unbound(domain: c_int = AF_INET) raises IoError -> Int32:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var sock_type = SOCK_DGRAM
        comptime if CompilationTarget.is_linux():
            sock_type |= SOCK_NONBLOCK_LINUX | SOCK_CLOEXEC_LINUX
        var raw_fd = sys_socket(domain, sock_type, 0)
        if raw_fd < 0:
            raise IoError.from_errno(errno_val())
        if domain == AF_INET6:
            _ = set_ipv6_only(raw_fd, True)
        comptime if CompilationTarget.is_macos():
            _ = set_nonblocking(raw_fd)
            _ = set_nosigpipe(raw_fd, True)
        return Int32(raw_fd)
    else:
        raise IoError.NOT_SUPPORTED


def _posix_udp_bind(
    addr_storage: sockaddr_storage,
    addr_len: UInt32,
    reuse_port: Bool = False,
) raises IoError -> Tuple[Int32, sockaddr_storage, UInt32]:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var domain = sockaddr_storage_family(addr_storage)
        var sock_type = SOCK_DGRAM
        comptime if CompilationTarget.is_linux():
            sock_type |= SOCK_NONBLOCK_LINUX | SOCK_CLOEXEC_LINUX
        var raw_fd = sys_socket(domain, sock_type, 0)
        if raw_fd < 0:
            raise IoError.from_errno(errno_val())
        if domain != AF_UNIX:
            _ = set_reuseaddr(raw_fd, True)
            if reuse_port:
                _ = set_reuseport(raw_fd, True)
            if domain == AF_INET6:
                _ = set_ipv6_only(raw_fd, True)
        comptime if CompilationTarget.is_macos():
            _ = set_nonblocking(raw_fd)
            _ = set_nosigpipe(raw_fd, True)

        var sa = addr_storage.copy()
        var rc_b = sys_bind(
            raw_fd,
            Pointer(to=sa).unsafe_bitcast[NoneType](),
            c_uint(addr_len),
        )
        _ = sa
        if rc_b != 0:
            var err = IoError.from_errno(errno_val())
            _ = close(raw_fd)
            raise err

        var bound_sa = sockaddr_storage()
        var bound_len = c_uint(size_of[sockaddr_storage]())
        var g_rc = getsockname(
            raw_fd,
            Pointer(to=bound_sa).unsafe_bitcast[NoneType](),
            Pointer(to=bound_len),
        )
        if g_rc != 0:
            var err = IoError.from_errno(errno_val())
            _ = close(raw_fd)
            raise err
        return (
            Int32(raw_fd),
            bound_sa^,
            UInt32(bound_len),
        )
    else:
        raise IoError.NOT_SUPPORTED


def _posix_shutdown(fd: Int32, how: Int32) raises IoError:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var rc = sys_shutdown(c_int(fd), c_int(how))
        if rc != 0:
            raise IoError.from_errno(errno_val())
    else:
        raise IoError.NOT_SUPPORTED


def _posix_local_addr(
    fd: Int32,
) raises IoError -> Tuple[sockaddr_storage, UInt32]:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var sa = sockaddr_storage()
        var sa_len = c_uint(size_of[sockaddr_storage]())
        var rc = getsockname(
            c_int(fd),
            Pointer(to=sa).unsafe_bitcast[NoneType](),
            Pointer(to=sa_len),
        )
        if rc != 0:
            raise IoError.from_errno(errno_val())
        return (sa^, UInt32(sa_len))
    else:
        raise IoError.NOT_SUPPORTED


def _posix_peer_addr(
    fd: Int32,
) raises IoError -> Tuple[sockaddr_storage, UInt32]:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var sa = sockaddr_storage()
        var sa_len = c_uint(size_of[sockaddr_storage]())
        var rc = getpeername(
            c_int(fd),
            Pointer(to=sa).unsafe_bitcast[NoneType](),
            Pointer(to=sa_len),
        )
        if rc != 0:
            raise IoError.from_errno(errno_val())
        return (sa^, UInt32(sa_len))
    else:
        raise IoError.NOT_SUPPORTED


def take_proactor_lease_or_raise[
    P: Proactor
](
    proactor: MutPointer[P, MutUnsafeUntrackedOrigin],
    bgid: UInt16,
    res: Int32,
    flags: UInt32,
) raises IoError -> BufLease:
    """Materializes a `BufLease` from any `Proactor` CQE result & flags."""
    return proactor[].take_lease_or_raise(bgid, res, flags)


def _posix_file_open(
    path: String, flags: c_int, mode: c_int = 0o644
) raises IoError -> Int32:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var raw_fd = open_file(path, flags, mode)
        if raw_fd < 0:
            raise IoError.from_errno(errno_val())
        return Int32(raw_fd)
    else:
        raise IoError.NOT_SUPPORTED


def _posix_file_openat(
    dirfd: Int32, rel_path: String, flags: c_int, mode: c_int = 0o644
) raises IoError -> Int32:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var raw_fd = openat_file(c_int(dirfd), rel_path, flags, mode)
        if raw_fd < 0:
            raise IoError.from_errno(errno_val())
        return Int32(raw_fd)
    else:
        raise IoError.NOT_SUPPORTED


def _posix_unlinkat(
    dirfd: Int32, rel_path: String, is_dir: Bool = False
) raises IoError:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var uflags = AT_REMOVEDIR if is_dir else c_int(0)
        while True:
            var rc = unlinkat_file(c_int(dirfd), rel_path, uflags)
            if rc == 0:
                return
            var err = IoError.from_errno(errno_val())
            if err == IoError.INTR:
                continue
            raise err
    else:
        raise IoError.NOT_SUPPORTED


struct _TraitsCanonicalizeCtx(not Movable):
    var path: String
    var out_buf: Array[UInt8, 4096]
    var out_len: Int

    def __init__(out self, path: String):
        self.path = path
        self.out_buf = Array[UInt8, 4096](fill=UInt8(0))
        self.out_len = 0


def _traits_canonicalize_cb(
    ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> Int32:
    var cc = ctx.unsafe_bitcast[_TraitsCanonicalizeCtx]()
    var buf_ptr = (
        cc[].out_buf.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var n = realpath_buf(cc[].path, buf_ptr)
    if n < 0:
        return Int32(n)
    cc[].out_len = Int(n)
    return Int32(0)


def _traits_canonicalize_sync(path: String) raises IoError -> String:
    var buf = Array[UInt8, 4096](fill=UInt8(0))
    var ptr = buf.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var n = realpath_buf(path, ptr)
    if n < 0:
        _ = buf
        raise IoError(Int32(n))
    var out = String(
        StringSpan(
            unsafe_from_utf8=Span[UInt8, ImmUnsafeUntrackedOrigin](
                unsafe_ptr=ptr.unsafe_mut_cast[False]().unsafe_origin_cast[
                    ImmUnsafeUntrackedOrigin
                ](),
                length=Int(n),
            )
        )
    )
    _ = buf
    return out^


@fieldwise_init
struct _TraitsReadDirCtx(Movable):
    var path: String
    var out_ptr: MutPointer[List[String], MutUnsafeUntrackedOrigin]


def _traits_read_dir_cb(
    ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> Int32:
    var rc = ctx.unsafe_bitcast[_TraitsReadDirCtx]()
    var d_opt = opendir(rc[].path)
    guard case .some(d) = d_opt else:
        return IoError.from_errno(errno_val()).code
    while True:
        var ent_opt = readdir(d)
        guard case .some(ent) = ent_opt else:
            break
        var name = dirent_name(ent)
        if name != "." and name != "..":
            rc[].out_ptr[].append(name^)
    _ = closedir(d)
    return Int32(0)


struct _IoTimeoutTimerBox(Defaultable, not Movable):
    """Offset-0 `IntrusiveOpHeader` overlay for `_IoRecvTimeoutOp`."""

    var hdr: IntrusiveOpHeader
    var owner: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var on_fire: def(
        MutOpaquePointer[MutUnsafeUntrackedOrigin], mut WorkerHandle
    ) thin -> None

    def __init__(out self):
        self.hdr = IntrusiveOpHeader(OpKind.TIMEOUT, Self._cb)
        self.owner = MutOpaquePointer[MutUnsafeUntrackedOrigin](
            unsafe_from_address=8
        )
        self.on_fire = Self._noop

    @staticmethod
    def _noop(
        o: MutOpaquePointer[MutUnsafeUntrackedOrigin], mut w: WorkerHandle
    ):
        pass

    @staticmethod
    def _cb(
        hdr_ptr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var box = hdr_ptr.unsafe_bitcast[Self]()
        box[].on_fire(box[].owner, worker)


struct _IoRecvTimeoutOp[P: Proactor, R: Receiver](not Movable, OperationState):
    """Zero-allocation cancel/stop-aware `recv` with `TimingWheel` deadline."""

    var io_header: IntrusiveOpHeader
    var timer_box: _IoTimeoutTimerBox
    var timer_node: TimerNode
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var length: Int
    var timeout_ns: UInt64
    var io_done: Bool
    var timer_done: Bool
    var timed_out: Bool
    var stopped: Bool
    var io_res: Int32
    var recv: MaybeUninit[Self.R]
    var has_recv: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        timeout_ns: UInt64,
        var recv: Self.R,
    ):
        self.io_header = IntrusiveOpHeader(OpKind.RECV, Self._on_io)
        self.timer_box = _IoTimeoutTimerBox()
        self.timer_node = TimerNode()
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length
        self.timeout_ns = timeout_ns
        self.io_done = False
        self.timer_done = False
        self.timed_out = False
        self.stopped = False
        self.io_res = 0
        self.recv = MaybeUninit[Self.R](recv^)
        self.has_recv = True
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        sp[].stopped = True
        if not sp[].timer_done:
            sp[].timer_done = True
            worker.cancel_timer(
                Pointer(to=sp[].timer_node).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
            )
        if not sp[].io_done:
            var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
            if hdr_ptr[].state != OpStateCode.DONE:
                hdr_ptr[].state = OpStateCode.CANCEL_PENDING
                sp[].proactor[].submit_cancel(hdr_ptr)
        sp[]._try_complete(worker)

    @staticmethod
    def _on_io(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        sp[].io_header.res = res
        sp[].io_header.flags = flags
        sp[].io_header.state = OpStateCode.DONE
        sp[].io_res = res
        sp[].io_done = True
        if not sp[].timer_done:
            sp[].timer_done = True
            worker.cancel_timer(
                Pointer(to=sp[].timer_node).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
            )
        sp[]._try_complete(worker)

    @staticmethod
    def _on_timeout(
        owner: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = owner.unsafe_bitcast[Self]()
        sp[].timer_done = True
        if not sp[].io_done:
            sp[].timed_out = True
            var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
            if hdr_ptr[].state != OpStateCode.DONE:
                hdr_ptr[].state = OpStateCode.CANCEL_PENDING
                sp[].proactor[].submit_cancel(hdr_ptr)
        sp[]._try_complete(worker)

    def _try_complete(mut self, mut worker: WorkerHandle):
        if not self.io_done or not self.timer_done or not self.has_recv:
            return
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        self.has_recv = False
        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
        if self.stopped and self.io_res == IoError.CANCELED.code:
            r^.set_stopped(worker)
        elif self.timed_out and self.io_res == IoError.CANCELED.code:
            r^.set_error(worker, IoError.TIMED_OUT)
        elif self.io_res < 0:
            r^.set_error(worker, IoError(self.io_res))
        else:
            r^.set_value(worker, Int(self.io_res))

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.io_header.state = OpStateCode.DONE
                        self.io_done = True
                        self.timer_done = True
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        self.timer_box.owner = self_ptr.unsafe_bitcast[NoneType]()
        self.timer_box.on_fire = Self._on_timeout
        var thdr = Pointer(to=self.timer_box.hdr).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var tnode = Pointer(to=self.timer_node).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        tnode[].header = Optional(thdr)
        worker.schedule_timer(tnode, self.timeout_ns)

        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.io_header.state = OpStateCode.SUBMITTED
        self.proactor[].submit_recv(
            hdr_ptr, self.fd, self.buf, self.length, worker
        )
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                not self.io_done
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct _IoRecvTimeoutSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = _IoRecvTimeoutOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var length: Int
    var timeout_ns: UInt64

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        timeout_ns: UInt64,
    ):
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length
        self.timeout_ns = timeout_ns

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self.proactor,
            self.fd,
            self.buf,
            self.length,
            self.timeout_ns,
            receiver^,
        )


struct _IoAcceptOp[P: Proactor, R: Receiver](not Movable, OperationState):
    var header: IntrusiveOpHeader
    var recv: MaybeUninit[Self.R]
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var listen_fd: Int32
    var has_recv: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        listen_fd: Int32,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.ACCEPT, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.listen_fd = listen_fd
        self.has_recv = True
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            self_ptr[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.header.state = OpStateCode.DONE
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.proactor[].submit_accept_multi(hdr_ptr, self.listen_fd, worker)
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                self.header.state != OpStateCode.DONE
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var self_ptr = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            self_ptr[]._stop_slot.unregister_if_registered()
        self_ptr[].header.res = res
        self_ptr[].header.flags = flags
        self_ptr[].header.state = OpStateCode.DONE
        if self_ptr[].has_recv:
            self_ptr[].has_recv = False
            var r = self_ptr[].recv.unsafe_ptr().unsafe_take_pointee()
            if res < 0:
                r^.set_error(worker, IoError(res))
            else:
                r^.set_value(worker, res)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct _IoAcceptSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = Int32
    comptime Error = IoError
    comptime OpState[R: Receiver] = _IoAcceptOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var listen_fd: Int32

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        listen_fd: Int32,
    ):
        self.proactor = proactor
        self.listen_fd = listen_fd

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self.proactor, self.listen_fd, receiver^)


struct _IoRecvOp[P: Proactor, R: Receiver](not Movable, OperationState):
    """Zero-allocation stop-aware `recv` operation state."""

    var header: IntrusiveOpHeader
    var recv: MaybeUninit[Self.R]
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var length: Int
    var stopped: Bool
    var has_recv: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.RECV, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length
        self.stopped = False
        self.has_recv = True
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            self_ptr[].stopped = True
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            self_ptr[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.header.state = OpStateCode.DONE
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.header.state = OpStateCode.SUBMITTED
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](self.buf)
        self.proactor[].submit_recv(
            hdr_ptr,
            self.fd,
            self.buf,
            self.length,
            worker,
        )
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                self.header.state != OpStateCode.DONE
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var self_ptr = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            self_ptr[]._stop_slot.unregister_if_registered()
        self_ptr[].header.res = res
        self_ptr[].header.flags = flags
        self_ptr[].header.state = OpStateCode.DONE
        if self_ptr[].has_recv:
            self_ptr[].has_recv = False
            var r = self_ptr[].recv.unsafe_ptr().unsafe_take_pointee()
            if self_ptr[].stopped and res == IoError.CANCELED.code:
                r^.set_stopped(worker)
            elif res < 0:
                r^.set_error(worker, IoError(res))
            else:
                r^.set_value(worker, Int(res))

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct _IoRecvSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = _IoRecvOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var length: Int

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
    ):
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self.proactor, self.fd, self.buf, self.length, receiver^
        )


struct _IoSendOp[P: Proactor, R: Receiver](not Movable, OperationState):
    """Zero-allocation stop-aware `send` operation state."""

    var header: IntrusiveOpHeader
    var recv: MaybeUninit[Self.R]
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]
    var length: Int
    var stopped: Bool
    var has_recv: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        length: Int,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.SEND, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length
        self.stopped = False
        self.has_recv = True
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        if (
            hdr_ptr[].state != OpStateCode.DONE
            and hdr_ptr[].state != OpStateCode.WAIT_NOTIF
        ):
            self_ptr[].stopped = True
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            self_ptr[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.header.state = OpStateCode.DONE
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.header.state = OpStateCode.SUBMITTED
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](self.buf)
        self.proactor[].submit_send(
            hdr_ptr,
            self.fd,
            self.buf,
            self.length,
            worker,
        )
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                self.header.state != OpStateCode.DONE
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var self_ptr = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            self_ptr[]._stop_slot.unregister_if_registered()
        self_ptr[].header.res = res
        self_ptr[].header.flags = flags
        self_ptr[].header.state = OpStateCode.DONE
        if self_ptr[].has_recv:
            self_ptr[].has_recv = False
            var r = self_ptr[].recv.unsafe_ptr().unsafe_take_pointee()
            if self_ptr[].stopped and res == IoError.CANCELED.code:
                r^.set_stopped(worker)
            elif res < 0:
                r^.set_error(worker, IoError(res))
            else:
                r^.set_value(worker, Int(res))

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct _IoSendSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = _IoSendOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]
    var length: Int

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        length: Int,
    ):
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self.proactor, self.fd, self.buf, self.length, receiver^
        )


struct _IoWritevOp[P: Proactor, R: Receiver](not Movable, OperationState):
    """Zero-allocation stop-aware `writev` operation state."""

    var header: IntrusiveOpHeader
    var recv: MaybeUninit[Self.R]
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin]
    var iovcnt: Int
    var stopped: Bool
    var has_recv: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
        iovcnt: Int,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.SEND, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.fd = fd
        self.iov = iov
        self.iovcnt = iovcnt
        self.stopped = False
        self.has_recv = True
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        if (
            hdr_ptr[].state != OpStateCode.DONE
            and hdr_ptr[].state != OpStateCode.WAIT_NOTIF
        ):
            self_ptr[].stopped = True
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            self_ptr[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.header.state = OpStateCode.DONE
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.header.state = OpStateCode.SUBMITTED
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](self.iov)
        self.proactor[].submit_writev(
            hdr_ptr, self.fd, self.iov, self.iovcnt, worker
        )
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                self.header.state != OpStateCode.DONE
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var self_ptr = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            self_ptr[]._stop_slot.unregister_if_registered()
        self_ptr[].header.res = res
        self_ptr[].header.flags = flags
        self_ptr[].header.state = OpStateCode.DONE
        if self_ptr[].has_recv:
            self_ptr[].has_recv = False
            var r = self_ptr[].recv.unsafe_ptr().unsafe_take_pointee()
            if self_ptr[].stopped and res == IoError.CANCELED.code:
                r^.set_stopped(worker)
            elif res < 0:
                r^.set_error(worker, IoError(res))
            else:
                r^.set_value(worker, Int(res))

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct _IoWritevSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = _IoWritevOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin]
    var iovcnt: Int

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
        iovcnt: Int,
    ):
        self.proactor = proactor
        self.fd = fd
        self.iov = iov
        self.iovcnt = iovcnt

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self.proactor, self.fd, self.iov, self.iovcnt, receiver^
        )


struct _IoConnectOp[P: Proactor, R: Receiver](not Movable, OperationState):
    """Zero-allocation stop-aware `connect` operation state."""

    var header: IntrusiveOpHeader
    var recv: MaybeUninit[Self.R]
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var addr_ptr: ImmOpaquePointer[ImmUnsafeUntrackedOrigin]
    var addr_len: UInt32
    var stopped: Bool
    var has_recv: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        addr_ptr: ImmOpaquePointer[ImmUnsafeUntrackedOrigin],
        addr_len: UInt32,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.CONNECT, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.fd = fd
        self.addr_ptr = addr_ptr
        self.addr_len = addr_len
        self.stopped = False
        self.has_recv = True
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            self_ptr[].stopped = True
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            self_ptr[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.header.state = OpStateCode.DONE
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.header.state = OpStateCode.SUBMITTED
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](self.addr_ptr)
        self.proactor[].submit_connect(
            hdr_ptr, self.fd, self.addr_ptr, self.addr_len, worker
        )
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                self.header.state != OpStateCode.DONE
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var self_ptr = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            self_ptr[]._stop_slot.unregister_if_registered()
        self_ptr[].header.res = res
        self_ptr[].header.flags = flags
        self_ptr[].header.state = OpStateCode.DONE
        if self_ptr[].has_recv:
            self_ptr[].has_recv = False
            var r = self_ptr[].recv.unsafe_ptr().unsafe_take_pointee()
            if self_ptr[].stopped and res == IoError.CANCELED.code:
                r^.set_stopped(worker)
            elif res < 0:
                r^.set_error(worker, IoError(res))
            else:
                r^.set_value(worker, None)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct _IoConnectSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = _IoConnectOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var addr_ptr: ImmOpaquePointer[ImmUnsafeUntrackedOrigin]
    var addr_len: UInt32

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        addr_ptr: ImmOpaquePointer[ImmUnsafeUntrackedOrigin],
        addr_len: UInt32,
    ):
        self.proactor = proactor
        self.fd = fd
        self.addr_ptr = addr_ptr
        self.addr_len = addr_len

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self.proactor, self.fd, self.addr_ptr, self.addr_len, receiver^
        )


struct _IoPollFdOp[P: Proactor, R: Receiver](not Movable, OperationState):
    """Zero-allocation stop-aware readiness poll (`POLLIN`/`POLLOUT`) operation state.
    """

    var header: IntrusiveOpHeader
    var recv: MaybeUninit[Self.R]
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var events: Int16
    var stopped: Bool
    var has_recv: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        events: Int16,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.POLL, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.fd = fd
        self.events = events
        self.stopped = False
        self.has_recv = True
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            self_ptr[].stopped = True
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            self_ptr[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.header.state = OpStateCode.DONE
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.header.state = OpStateCode.SUBMITTED
        self.proactor[].submit_poll_fd(hdr_ptr, self.fd, self.events, worker)
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                self.header.state != OpStateCode.DONE
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var self_ptr = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            self_ptr[]._stop_slot.unregister_if_registered()
        self_ptr[].header.res = res
        self_ptr[].header.flags = flags
        self_ptr[].header.state = OpStateCode.DONE
        if self_ptr[].has_recv:
            self_ptr[].has_recv = False
            var r = self_ptr[].recv.unsafe_ptr().unsafe_take_pointee()
            if self_ptr[].stopped and res == IoError.CANCELED.code:
                r^.set_stopped(worker)
            elif res < 0:
                r^.set_error(worker, IoError(res))
            else:
                r^.set_value(worker, None)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct _IoPollFdSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = _IoPollFdOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var events: Int16

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        events: Int16,
    ):
        self.proactor = proactor
        self.fd = fd
        self.events = events

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self.proactor, self.fd, self.events, receiver^)


struct _IoProcExitOp[P: Proactor, R: Receiver](not Movable, OperationState):
    """Zero-allocation stop-aware event-driven child-exit waiter."""

    var header: IntrusiveOpHeader
    var recv: MaybeUninit[Self.R]
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var pid: Int32
    var stopped: Bool
    var has_recv: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        pid: Int32,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.POLL, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.pid = pid
        self.stopped = False
        self.has_recv = True
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            self_ptr[].stopped = True
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            self_ptr[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.header.state = OpStateCode.DONE
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.header.state = OpStateCode.SUBMITTED
        self.proactor[].submit_proc_exit(hdr_ptr, self.pid, worker)
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                self.header.state != OpStateCode.DONE
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var self_ptr = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            self_ptr[]._stop_slot.unregister_if_registered()
        self_ptr[].header.res = res
        self_ptr[].header.flags = flags
        self_ptr[].header.state = OpStateCode.DONE
        if self_ptr[].has_recv:
            self_ptr[].has_recv = False
            var r = self_ptr[].recv.unsafe_ptr().unsafe_take_pointee()
            if self_ptr[].stopped and res == IoError.CANCELED.code:
                r^.set_stopped(worker)
            elif res < 0:
                r^.set_error(worker, IoError(res))
            else:
                r^.set_value(worker, None)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct _IoProcExitSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = _IoProcExitOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var pid: Int32

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        pid: Int32,
    ):
        self.proactor = proactor
        self.pid = pid

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self.proactor, self.pid, receiver^)


struct _IoSendTimeoutOp[P: Proactor, R: Receiver](not Movable, OperationState):
    """Zero-allocation cancel/stop-aware `send` with `TimingWheel` deadline."""

    var io_header: IntrusiveOpHeader
    var timer_box: _IoTimeoutTimerBox
    var timer_node: TimerNode
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]
    var length: Int
    var timeout_ns: UInt64
    var io_done: Bool
    var timer_done: Bool
    var timed_out: Bool
    var stopped: Bool
    var io_res: Int32
    var recv: MaybeUninit[Self.R]
    var has_recv: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        length: Int,
        timeout_ns: UInt64,
        var recv: Self.R,
    ):
        self.io_header = IntrusiveOpHeader(OpKind.SEND, Self._on_io)
        self.timer_box = _IoTimeoutTimerBox()
        self.timer_node = TimerNode()
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length
        self.timeout_ns = timeout_ns
        self.io_done = False
        self.timer_done = False
        self.timed_out = False
        self.stopped = False
        self.io_res = 0
        self.recv = MaybeUninit[Self.R](recv^)
        self.has_recv = True
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        sp[].stopped = True
        if not sp[].timer_done:
            sp[].timer_done = True
            worker.cancel_timer(
                Pointer(to=sp[].timer_node).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
            )
        if not sp[].io_done:
            var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
            if (
                hdr_ptr[].state != OpStateCode.DONE
                and hdr_ptr[].state != OpStateCode.WAIT_NOTIF
            ):
                hdr_ptr[].state = OpStateCode.CANCEL_PENDING
                sp[].proactor[].submit_cancel(hdr_ptr)
        sp[]._try_complete(worker)

    @staticmethod
    def _on_io(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        if (flags & IORING_CQE_F_NOTIF) != 0:
            if sp[].io_header.state != OpStateCode.WAIT_NOTIF:
                sp[].io_header.res = res
            sp[].io_header.flags = flags
            sp[].io_header.state = OpStateCode.DONE
        else:
            sp[].io_header.res = res
            sp[].io_header.flags = flags
            if (
                sp[].io_header.op_kind == OpKind.SEND_ZC
                and (flags & IORING_CQE_F_MORE) != 0
            ):
                sp[].io_header.state = OpStateCode.WAIT_NOTIF
                return
            sp[].io_header.state = OpStateCode.DONE
        sp[].io_res = sp[].io_header.res
        sp[].io_done = True
        if not sp[].timer_done:
            sp[].timer_done = True
            worker.cancel_timer(
                Pointer(to=sp[].timer_node).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
            )
        sp[]._try_complete(worker)

    @staticmethod
    def _on_timeout(
        owner: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = owner.unsafe_bitcast[Self]()
        sp[].timer_done = True
        if not sp[].io_done:
            sp[].timed_out = True
            var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
            if (
                hdr_ptr[].state != OpStateCode.DONE
                and hdr_ptr[].state != OpStateCode.WAIT_NOTIF
            ):
                hdr_ptr[].state = OpStateCode.CANCEL_PENDING
                sp[].proactor[].submit_cancel(hdr_ptr)
        sp[]._try_complete(worker)

    def _try_complete(mut self, mut worker: WorkerHandle):
        if not self.io_done or not self.timer_done or not self.has_recv:
            return
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        self.has_recv = False
        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
        if self.stopped and self.io_res == IoError.CANCELED.code:
            r^.set_stopped(worker)
        elif self.timed_out and self.io_res == IoError.CANCELED.code:
            r^.set_error(worker, IoError.TIMED_OUT)
        elif self.io_res < 0:
            r^.set_error(worker, IoError(self.io_res))
        else:
            r^.set_value(worker, Int(self.io_res))

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.io_header.state = OpStateCode.DONE
                        self.io_done = True
                        self.timer_done = True
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        self.timer_box.owner = self_ptr.unsafe_bitcast[NoneType]()
        self.timer_box.on_fire = Self._on_timeout
        var thdr = Pointer(to=self.timer_box.hdr).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var tnode = Pointer(to=self.timer_node).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        tnode[].header = Optional(thdr)
        worker.schedule_timer(tnode, self.timeout_ns)

        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.io_header.state = OpStateCode.SUBMITTED
        self.proactor[].submit_send(
            hdr_ptr, self.fd, self.buf, self.length, worker
        )
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                not self.io_done
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct _IoSendTimeoutSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = _IoSendTimeoutOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]
    var length: Int
    var timeout_ns: UInt64

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        length: Int,
        timeout_ns: UInt64,
    ):
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length
        self.timeout_ns = timeout_ns

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self.proactor,
            self.fd,
            self.buf,
            self.length,
            self.timeout_ns,
            receiver^,
        )


struct _IoRecvBufferedOp[P: Proactor, R: Receiver](not Movable, OperationState):
    """Zero-allocation stop-aware `recv_buffered` producing a linear `BufLease`.
    """

    var header: IntrusiveOpHeader
    var recv: MaybeUninit[Self.R]
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var bgid: UInt16
    var has_recv: Bool
    var stopped: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        bgid: UInt16,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.RECV_BUFFERED, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.fd = fd
        self.bgid = bgid
        self.has_recv = True
        self.stopped = False
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        sp[].stopped = True
        var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            sp[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.header.state = OpStateCode.DONE
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.proactor[].submit_recv_buffered(
            hdr_ptr, self.fd, self.bgid, worker
        )
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                self.header.state != OpStateCode.DONE
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            sp[]._stop_slot.unregister_if_registered()
        sp[].header.res = res
        sp[].header.flags = flags
        sp[].header.state = OpStateCode.DONE
        if not sp[].has_recv:
            if res > 0 and (flags & IORING_CQE_F_BUFFER) != 0:
                var bid = UInt16((flags >> IORING_CQE_BUFFER_SHIFT) & 0xFFFF)
                sp[].proactor[].recycle_buf(sp[].bgid, bid, flags)
            return
        sp[].has_recv = False
        var r = sp[].recv.unsafe_ptr().unsafe_take_pointee()
        if sp[].stopped and res == IoError.CANCELED.code:
            r^.set_stopped(worker)
        elif res < 0:
            r^.set_error(worker, IoError(res))
        elif res == 0:
            r^.set_error(worker, IoError.EOF)
        else:
            try:
                var lease = take_proactor_lease_or_raise(
                    sp[].proactor, sp[].bgid, res, flags
                )
                r^.set_value(worker, lease^)
            except err:
                r^.set_error(worker, err)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct _IoRecvBufferedSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = BufLease
    comptime Error = IoError
    comptime OpState[R: Receiver] = _IoRecvBufferedOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var bgid: UInt16

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        bgid: UInt16 = 0,
    ):
        self.proactor = proactor
        self.fd = fd
        self.bgid = bgid

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self.proactor, self.fd, self.bgid, receiver^)


struct _IoRecvBufferedTimeoutOp[P: Proactor, R: Receiver](
    not Movable, OperationState
):
    """Zero-allocation cancel/stop-aware `recv_buffered` with `TimingWheel` deadline.
    """

    var io_header: IntrusiveOpHeader
    var timer_box: _IoTimeoutTimerBox
    var timer_node: TimerNode
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var bgid: UInt16
    var timeout_ns: UInt64
    var io_done: Bool
    var timer_done: Bool
    var timed_out: Bool
    var stopped: Bool
    var io_res: Int32
    var io_flags: UInt32
    var recv: MaybeUninit[Self.R]
    var has_recv: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        bgid: UInt16,
        timeout_ns: UInt64,
        var recv: Self.R,
    ):
        self.io_header = IntrusiveOpHeader(OpKind.RECV_BUFFERED, Self._on_io)
        self.timer_box = _IoTimeoutTimerBox()
        self.timer_node = TimerNode()
        self.proactor = proactor
        self.fd = fd
        self.bgid = bgid
        self.timeout_ns = timeout_ns
        self.io_done = False
        self.timer_done = False
        self.timed_out = False
        self.stopped = False
        self.io_res = 0
        self.io_flags = 0
        self.recv = MaybeUninit[Self.R](recv^)
        self.has_recv = True
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        sp[].stopped = True
        if not sp[].timer_done:
            sp[].timer_done = True
            worker.cancel_timer(
                Pointer(to=sp[].timer_node).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
            )
        if not sp[].io_done:
            var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
            if hdr_ptr[].state != OpStateCode.DONE:
                hdr_ptr[].state = OpStateCode.CANCEL_PENDING
                sp[].proactor[].submit_cancel(hdr_ptr)
        sp[]._try_complete(worker)

    @staticmethod
    def _on_io(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        sp[].io_header.res = res
        sp[].io_header.flags = flags
        sp[].io_header.state = OpStateCode.DONE
        sp[].io_res = res
        sp[].io_flags = flags
        sp[].io_done = True
        if not sp[].timer_done:
            sp[].timer_done = True
            worker.cancel_timer(
                Pointer(to=sp[].timer_node).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
            )
        sp[]._try_complete(worker)

    @staticmethod
    def _on_timeout(
        owner: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = owner.unsafe_bitcast[Self]()
        sp[].timer_done = True
        if not sp[].io_done:
            sp[].timed_out = True
            var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
            if hdr_ptr[].state != OpStateCode.DONE:
                hdr_ptr[].state = OpStateCode.CANCEL_PENDING
                sp[].proactor[].submit_cancel(hdr_ptr)
        sp[]._try_complete(worker)

    def _try_complete(mut self, mut worker: WorkerHandle):
        if not self.io_done or not self.timer_done:
            return
        if not self.has_recv:
            if self.io_res > 0 and (self.io_flags & IORING_CQE_F_BUFFER) != 0:
                var bid = UInt16(
                    (self.io_flags >> IORING_CQE_BUFFER_SHIFT) & 0xFFFF
                )
                self.proactor[].recycle_buf(self.bgid, bid, self.io_flags)
            return
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        self.has_recv = False
        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
        if self.stopped and self.io_res == IoError.CANCELED.code:
            r^.set_stopped(worker)
        elif self.timed_out and self.io_res == IoError.CANCELED.code:
            r^.set_error(worker, IoError.TIMED_OUT)
        elif self.io_res < 0:
            r^.set_error(worker, IoError(self.io_res))
        elif self.io_res == 0:
            r^.set_error(worker, IoError.EOF)
        else:
            try:
                var lease = take_proactor_lease_or_raise(
                    self.proactor, self.bgid, self.io_res, self.io_flags
                )
                r^.set_value(worker, lease^)
            except err:
                r^.set_error(worker, err)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.io_header.state = OpStateCode.DONE
                        self.io_done = True
                        self.timer_done = True
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        self.timer_box.owner = self_ptr.unsafe_bitcast[NoneType]()
        self.timer_box.on_fire = Self._on_timeout
        var thdr = Pointer(to=self.timer_box.hdr).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var tnode = Pointer(to=self.timer_node).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        tnode[].header = Optional(thdr)
        worker.schedule_timer(tnode, self.timeout_ns)

        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.io_header.state = OpStateCode.SUBMITTED
        self.proactor[].submit_recv_buffered(
            hdr_ptr, self.fd, self.bgid, worker
        )
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                not self.io_done
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct _IoRecvBufferedTimeoutSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = BufLease
    comptime Error = IoError
    comptime OpState[R: Receiver] = _IoRecvBufferedTimeoutOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var bgid: UInt16
    var timeout_ns: UInt64

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        bgid: UInt16,
        timeout_ns: UInt64,
    ):
        self.proactor = proactor
        self.fd = fd
        self.bgid = bgid
        self.timeout_ns = timeout_ns

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self.proactor,
            self.fd,
            self.bgid,
            self.timeout_ns,
            receiver^,
        )


@inline(.always)
def _traits_pipe_read(fd: c_int, buf: MutOpaquePointer[_], length: Int) -> Int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return Int(external_call["read", c_ssize_t](fd, buf, c_size_t(length)))
    else:
        return -1


@inline(.always)
def _traits_pipe_write(fd: c_int, buf: ImmOpaquePointer[_], length: Int) -> Int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return Int(external_call["write", c_ssize_t](fd, buf, c_size_t(length)))
    else:
        return -1


struct _IoRecvFromOp[P: Proactor, R: Receiver](not Movable, OperationState):
    """Zero-allocation stop-aware `recvmsg` datagram operation."""

    var header: IntrusiveOpHeader
    var recv: MaybeUninit[Self.R]
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin]
    var has_recv: Bool
    var stopped: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.RECV_FROM, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.fd = fd
        self.msg = msg
        self.has_recv = True
        self.stopped = False
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        sp[].stopped = True
        var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            sp[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.header.state = OpStateCode.DONE
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.proactor[].submit_recv_from(hdr_ptr, self.fd, self.msg, worker)
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                self.header.state != OpStateCode.DONE
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            sp[]._stop_slot.unregister_if_registered()
        sp[].header.res = res
        sp[].header.flags = flags
        sp[].header.state = OpStateCode.DONE
        if sp[].has_recv:
            sp[].has_recv = False
            var r = sp[].recv.unsafe_ptr().unsafe_take_pointee()
            if sp[].stopped and res == IoError.CANCELED.code:
                r^.set_stopped(worker)
            elif res < 0:
                r^.set_error(worker, IoError(res))
            else:
                r^.set_value(worker, Int(res))

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct _IoRecvFromSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = _IoRecvFromOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
    ):
        self.proactor = proactor
        self.fd = fd
        self.msg = msg

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self.proactor, self.fd, self.msg, receiver^)


struct _IoRecvFromTimeoutOp[P: Proactor, R: Receiver](
    not Movable, OperationState
):
    """Zero-allocation cancel/stop-aware `recvmsg` with `TimingWheel` deadline.
    """

    var io_header: IntrusiveOpHeader
    var timer_box: _IoTimeoutTimerBox
    var timer_node: TimerNode
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin]
    var timeout_ns: UInt64
    var io_done: Bool
    var timer_done: Bool
    var timed_out: Bool
    var stopped: Bool
    var io_res: Int32
    var recv: MaybeUninit[Self.R]
    var has_recv: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        timeout_ns: UInt64,
        var recv: Self.R,
    ):
        self.io_header = IntrusiveOpHeader(OpKind.RECV_FROM, Self._on_io)
        self.timer_box = _IoTimeoutTimerBox()
        self.timer_node = TimerNode()
        self.proactor = proactor
        self.fd = fd
        self.msg = msg
        self.timeout_ns = timeout_ns
        self.io_done = False
        self.timer_done = False
        self.timed_out = False
        self.stopped = False
        self.io_res = 0
        self.recv = MaybeUninit[Self.R](recv^)
        self.has_recv = True
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        sp[].stopped = True
        if not sp[].timer_done:
            sp[].timer_done = True
            worker.cancel_timer(
                Pointer(to=sp[].timer_node).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
            )
        if not sp[].io_done:
            var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
            if hdr_ptr[].state != OpStateCode.DONE:
                hdr_ptr[].state = OpStateCode.CANCEL_PENDING
                sp[].proactor[].submit_cancel(hdr_ptr)
        sp[]._try_complete(worker)

    @staticmethod
    def _on_io(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        sp[].io_header.res = res
        sp[].io_header.flags = flags
        sp[].io_header.state = OpStateCode.DONE
        sp[].io_res = res
        sp[].io_done = True
        if not sp[].timer_done:
            sp[].timer_done = True
            worker.cancel_timer(
                Pointer(to=sp[].timer_node).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
            )
        sp[]._try_complete(worker)

    @staticmethod
    def _on_timeout(
        owner: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = owner.unsafe_bitcast[Self]()
        sp[].timer_done = True
        if not sp[].io_done:
            sp[].timed_out = True
            var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
            if hdr_ptr[].state != OpStateCode.DONE:
                hdr_ptr[].state = OpStateCode.CANCEL_PENDING
                sp[].proactor[].submit_cancel(hdr_ptr)
        sp[]._try_complete(worker)

    def _try_complete(mut self, mut worker: WorkerHandle):
        if not self.io_done or not self.timer_done or not self.has_recv:
            return
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        self.has_recv = False
        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
        if self.stopped and self.io_res == IoError.CANCELED.code:
            r^.set_stopped(worker)
        elif self.timed_out and self.io_res == IoError.CANCELED.code:
            r^.set_error(worker, IoError.TIMED_OUT)
        elif self.io_res < 0:
            r^.set_error(worker, IoError(self.io_res))
        else:
            r^.set_value(worker, Int(self.io_res))

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.io_header.state = OpStateCode.DONE
                        self.io_done = True
                        self.timer_done = True
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        self.timer_box.owner = self_ptr.unsafe_bitcast[NoneType]()
        self.timer_box.on_fire = Self._on_timeout
        var thdr = Pointer(to=self.timer_box.hdr).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var tnode = Pointer(to=self.timer_node).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        tnode[].header = Optional(thdr)
        worker.schedule_timer(tnode, self.timeout_ns)

        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.io_header.state = OpStateCode.SUBMITTED
        self.proactor[].submit_recv_from(hdr_ptr, self.fd, self.msg, worker)
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                not self.io_done
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct _IoRecvFromTimeoutSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = _IoRecvFromTimeoutOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin]
    var timeout_ns: UInt64

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        timeout_ns: UInt64,
    ):
        self.proactor = proactor
        self.fd = fd
        self.msg = msg
        self.timeout_ns = timeout_ns

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self.proactor, self.fd, self.msg, self.timeout_ns, receiver^
        )


struct _IoSendToOp[P: Proactor, R: Receiver](not Movable, OperationState):
    """Zero-allocation stop-aware `sendmsg` datagram operation."""

    var header: IntrusiveOpHeader
    var recv: MaybeUninit[Self.R]
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin]
    var has_recv: Bool
    var stopped: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.SEND_TO, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.fd = fd
        self.msg = msg
        self.has_recv = True
        self.stopped = False
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        sp[].stopped = True
        var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            sp[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.header.state = OpStateCode.DONE
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.proactor[].submit_send_to(hdr_ptr, self.fd, self.msg, worker)
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                self.header.state != OpStateCode.DONE
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            sp[]._stop_slot.unregister_if_registered()
        sp[].header.res = res
        sp[].header.flags = flags
        sp[].header.state = OpStateCode.DONE
        if sp[].has_recv:
            sp[].has_recv = False
            var r = sp[].recv.unsafe_ptr().unsafe_take_pointee()
            if sp[].stopped and res == IoError.CANCELED.code:
                r^.set_stopped(worker)
            elif res < 0:
                r^.set_error(worker, IoError(res))
            else:
                r^.set_value(worker, Int(res))

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct _IoSendToSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = _IoSendToOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
    ):
        self.proactor = proactor
        self.fd = fd
        self.msg = msg

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self.proactor, self.fd, self.msg, receiver^)


struct _IoPipeReadOp[P: Proactor, R: Receiver](not Movable, OperationState):
    """Zero-allocation stop-aware async pipe `read` operation."""

    var header: IntrusiveOpHeader
    var recv: MaybeUninit[Self.R]
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var length: Int
    var has_recv: Bool
    var stopped: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.RECV, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length
        self.has_recv = True
        self.stopped = False
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        sp[].stopped = True
        var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            sp[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.header.state = OpStateCode.DONE
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.proactor[].submit_pipe_read(
            hdr_ptr, self.fd, self.buf, self.length, worker
        )
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                self.header.state != OpStateCode.DONE
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            sp[]._stop_slot.unregister_if_registered()
        sp[].header.res = res
        sp[].header.flags = flags
        sp[].header.state = OpStateCode.DONE
        if sp[].has_recv:
            sp[].has_recv = False
            var r = sp[].recv.unsafe_ptr().unsafe_take_pointee()
            if sp[].stopped and res == IoError.CANCELED.code:
                r^.set_stopped(worker)
            elif res < 0:
                r^.set_error(worker, IoError(res))
            else:
                r^.set_value(worker, Int(res))

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct _IoPipeReadSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = _IoPipeReadOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var length: Int

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
    ):
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self.proactor, self.fd, self.buf, self.length, receiver^
        )


struct _IoPipeWriteOp[P: Proactor, R: Receiver](not Movable, OperationState):
    """Zero-allocation stop-aware async pipe `write` operation."""

    var header: IntrusiveOpHeader
    var recv: MaybeUninit[Self.R]
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]
    var length: Int
    var has_recv: Bool
    var stopped: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        length: Int,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.SEND, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length
        self.has_recv = True
        self.stopped = False
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        sp[].stopped = True
        var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            sp[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.header.state = OpStateCode.DONE
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.proactor[].submit_pipe_write(
            hdr_ptr, self.fd, self.buf, self.length, worker
        )
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                self.header.state != OpStateCode.DONE
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            sp[]._stop_slot.unregister_if_registered()
        sp[].header.res = res
        sp[].header.flags = flags
        sp[].header.state = OpStateCode.DONE
        if sp[].has_recv:
            sp[].has_recv = False
            var r = sp[].recv.unsafe_ptr().unsafe_take_pointee()
            if sp[].stopped and res == IoError.CANCELED.code:
                r^.set_stopped(worker)
            elif res < 0:
                r^.set_error(worker, IoError(res))
            else:
                r^.set_value(worker, Int(res))

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct _IoPipeWriteSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = _IoPipeWriteOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]
    var length: Int

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        length: Int,
    ):
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self.proactor, self.fd, self.buf, self.length, receiver^
        )


# ===-----------------------------------------------------------------------===#
# Monomorphized `trait Io`
# ===-----------------------------------------------------------------------===#


trait Io(BufferRecycler):
    """Zero-vtable Zig-style monomorphized I/O capability passed explicitly in registers.

    Refines `BufferRecycler` so linear `BufLease` values can be released or
    scoped directly through any `io: I` (`lease^.release(io)` or
    `with lease^.scope(io) as data:`).
    """

    comptime Fd = Int32

    def worker[origin: MutOrigin](ref[origin] self) -> ref[origin] WorkerHandle:
        ...

    def supports_concurrency(self) -> Bool:
        ...

    def async_op[S: Sender](mut self, var sender: S) raises IoError -> S.Value:
        ...

    def async_op_stoppable[
        S: Sender
    ](mut self, var sender: S, stop_token: StopToken) raises IoError -> S.Value:
        """Awaits `sender` with cooperative `stop_token` cancellation."""
        if stop_token.stop_possible():
            return self.async_op(WithStopToken(sender^, stop_token))
        return self.async_op(sender^)

    def async_run[F: def(mut Self) -> None](mut self, var f: F):
        ...

    def async_run[
        F: def(mut Self) raises IoError -> None
    ](mut self, var f: F) raises IoError:
        ...

    def concurrent[F: def(mut Self) -> None](mut self, var f: F) raises IoError:
        ...

    def concurrent[
        F: def(mut Self) raises IoError -> None
    ](mut self, var f: F) raises IoError:
        ...

    def io_shard_slab_ptr(
        mut self,
    ) -> Optional[MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]]:
        return None

    def io_spawn_raw(
        mut self,
        entry: IoSpawnEntryFn,
        arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        done_node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
    ) raises IoError:
        ...

    def io_spawn_raw_with_stack(
        mut self,
        entry: IoSpawnEntryFn,
        arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        done_node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
        usable_stack_bytes: Int,
    ) raises IoError:
        """Spawns a task with a requested usable stack size (defaults to `io_spawn_raw`).
        """
        self.io_spawn_raw(entry, arg, done_node)

    def io_await_wait_node(
        mut self, node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin]
    ) raises IoError:
        ...

    def io_yield(mut self) raises IoError:
        ...

    def io_accept(mut self, listen_fd: Int32) raises IoError -> Int32:
        ...

    def io_connect(
        mut self,
        fd: Int32,
        addr_ptr: ImmOpaquePointer[_],
        addr_len: UInt32,
    ) raises IoError:
        ...

    def io_recv(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
    ) raises IoError -> Int:
        ...

    def io_recv_buffered(
        mut self, fd: Int32, bgid: UInt16
    ) raises IoError -> BufLease:
        ...

    def io_send(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Int:
        ...

    def io_writev(
        mut self,
        fd: Int32,
        iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
        iovcnt: Int,
    ) raises IoError -> Int:
        raise IoError.NOT_SUPPORTED

    def io_readv(
        mut self,
        fd: Int32,
        iov: MutPointer[iovec, MutUnsafeUntrackedOrigin],
        iovcnt: Int,
    ) raises IoError -> Int:
        raise IoError.NOT_SUPPORTED

    def io_send_stoppable(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Int:
        raise IoError.NOT_SUPPORTED

    def io_recv_stoppable(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Int:
        raise IoError.NOT_SUPPORTED

    def io_wait_pid(mut self, pid: Int32) raises IoError:
        raise IoError.NOT_SUPPORTED

    def io_wait_pid_stoppable(
        mut self, pid: Int32, stop_token: StopToken
    ) raises IoError:
        raise IoError.NOT_SUPPORTED

    def io_recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        ...

    @inline(.always)
    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        self.io_recycle_buf(bgid, bid, flags)

    def io_file_read(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        offset: Int64,
    ) raises IoError -> Int:
        ...

    def io_file_write(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
        offset: Int64,
    ) raises IoError -> Int:
        ...

    def io_fsync(mut self, fd: Int32, full_sync: Bool) raises IoError:
        ...

    def io_close(mut self, fd: Int32) raises IoError:
        ...

    def io_sleep_ns(mut self, delay_ns: UInt64) raises IoError:
        ...

    @inline(.always)
    def sleep(mut self, duration: Duration) raises IoError:
        """Sleeps for `duration` using the backend's monotonic or simulated clock.
        """
        self.io_sleep_ns(duration.as_ns())

    @inline(.always)
    def yield_now(mut self) raises IoError:
        """Cooperatively yields execution to other ready tasks on this shard."""
        self.io_yield()

    @inline(.always)
    def io_tcp_bind(
        mut self,
        addr_storage: sockaddr_storage,
        addr_len: UInt32,
        reuse_port: Bool = True,
        backlog: Int32 = 128,
    ) raises IoError -> Tuple[Int32, sockaddr_storage, UInt32]:
        return _posix_tcp_bind(addr_storage, addr_len, reuse_port, backlog)

    @inline(.always)
    def io_tcp_connect(
        mut self,
        addr_storage: sockaddr_storage,
        addr_len: UInt32,
    ) raises IoError -> Int32:
        return _posix_tcp_connect(self, addr_storage, addr_len)

    @inline(.always)
    def io_tcp_connect_with(
        mut self,
        addr_storage: sockaddr_storage,
        addr_len: UInt32,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int32:
        return _posix_tcp_connect_with(
            self, addr_storage, addr_len, timeout, stop_token
        )

    @inline(.always)
    def io_file_open(
        mut self, path: String, flags: c_int, mode: c_int = 0o644
    ) raises IoError -> Int32:
        return _posix_file_open(path, flags, mode)

    def io_blocking(
        mut self,
        work_fn: BlockingWorkFn,
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ) raises IoError -> Int32:
        raise IoError.NOT_SUPPORTED

    def io_openat(
        mut self, path: String, flags: c_int, mode: c_int = 0o644
    ) raises IoError -> Int32:
        return self.io_file_open(path, flags, mode)

    def io_openat(
        mut self,
        dirfd: Int32,
        rel_path: String,
        flags: c_int,
        mode: c_int = 0o644,
    ) raises IoError -> Int32:
        """Opens `rel_path` relative to directory descriptor `dirfd` (`O_NOFOLLOW`/`O_DIRECTORY`).
        """
        return _posix_file_openat(dirfd, rel_path, flags, mode)

    def io_fstat(mut self, fd: Int32) raises IoError -> ProactorFileStat:
        """Queries file metadata for an already-open descriptor `fd`."""
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var st = stat_t()
            while True:
                var rc = posix_fstat(c_int(fd), Pointer(to=st))
                if rc == 0:
                    return ProactorFileStat(
                        st.st_mode(),
                        st.st_size(),
                        st.st_ino(),
                        st.st_mtime_sec(),
                        st.st_mtime_nsec(),
                    )
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_canonicalize(mut self, path: String) raises IoError -> String:
        """Resolves a canonical filesystem path (off-reactor via `io_blocking` when supported).
        """
        return _traits_canonicalize_sync(path)

    def io_statx(
        mut self, path: String, follow_symlinks: Bool = True
    ) raises IoError -> ProactorFileStat:
        raise IoError.NOT_SUPPORTED

    def io_mkdirat(mut self, path: String, mode: c_int = 0o755) raises IoError:
        raise IoError.NOT_SUPPORTED

    def io_unlinkat(
        mut self, path: String, is_dir: Bool = False
    ) raises IoError:
        raise IoError.NOT_SUPPORTED

    def io_unlinkat(
        mut self, dirfd: Int32, rel_path: String, is_dir: Bool = False
    ) raises IoError:
        """Unlinks `rel_path` relative to directory descriptor `dirfd`."""
        _posix_unlinkat(dirfd, rel_path, is_dir)

    def io_renameat(mut self, src: String, dst: String) raises IoError:
        raise IoError.NOT_SUPPORTED

    def io_ftruncate(mut self, fd: Int32, size: Int64) raises IoError:
        raise IoError.NOT_SUPPORTED

    def io_read_dir(mut self, path: String) raises IoError -> List[String]:
        raise IoError.NOT_SUPPORTED

    @inline(.always)
    def io_shard_id(self) -> Int:
        """Returns the 0-based shard index executing this `Io` capability (0 default).
        """
        return 0

    @inline(.always)
    def io_now_ns(mut self) -> UInt64:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            return clock_gettime_nsec_np(CLOCK_MONOTONIC)
        else:
            return 0

    @inline(.always)
    def io_wall_now_ns(mut self) -> UInt64:
        """Returns Unix epoch wall-clock time in nanoseconds (virtual under `SimProactor`).
        """
        return WallClock.now_unix_ns()

    def io_fill_random(mut self, buf: Span[mut=True, UInt8, _]) raises IoError:
        """Fills `buf` with cryptographically secure random bytes (deterministic PRNG under `SimProactor`).
        """
        _sys_fill_random(buf)

    def io_try_recv(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
    ) raises IoError -> Int:
        """Non-blocking single `recv` probe (`>0` bytes, `0` EOF, or raises `IoError.AGAIN`).
        """
        if fd < 0:
            raise IoError.BADF
        if length <= 0:
            return 0
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            while True:
                var n = recv(
                    c_int(fd),
                    buf.unsafe_bitcast[NoneType](),
                    length,
                    MSG_DONTWAIT,
                )
                if n >= 0:
                    return n
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_poll_readable(
        mut self,
        fd: Int32,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError:
        """Waits until `fd` is readable (or EOF/error) without consuming bytes.
        """
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if self.io_is_simulated():
            raise IoError.NOT_SUPPORTED
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            if case .some(dur) = timeout:
                var ms = Int(dur.as_ms())
                if dur.as_ns() > 0 and ms == 0:
                    ms = 1
                if not _wait_fd_poll_timeout(c_int(fd), _POLLIN, c_int(ms)):
                    raise IoError.TIMED_OUT
            else:
                _wait_fd_poll(c_int(fd), _POLLIN)
        else:
            raise IoError.NOT_SUPPORTED

    def io_poll_writable(
        mut self,
        fd: Int32,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError:
        """Waits until `fd` is writable without transferring bytes."""
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if self.io_is_simulated():
            raise IoError.NOT_SUPPORTED
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            if case .some(dur) = timeout:
                var ms = Int(dur.as_ms())
                if dur.as_ns() > 0 and ms == 0:
                    ms = 1
                if not _wait_fd_poll_timeout(c_int(fd), _POLLOUT, c_int(ms)):
                    raise IoError.TIMED_OUT
            else:
                _wait_fd_poll(c_int(fd), _POLLOUT)
        else:
            raise IoError.NOT_SUPPORTED

    def io_wait_readable_either(
        mut self, fd0: Int32, fd1: Int32
    ) raises IoError:
        """Waits until either `fd0` or `fd1` becomes readable (event-driven)."""
        if not self.supports_concurrency():
            _wait_two_fds_poll(c_int(fd0), c_int(fd1), _POLLIN)
            return
        var ss = StopSource()
        var tok0 = ss.token()
        var tok1 = ss.token()
        var ss_ptr = Pointer(to=ss).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var grp = IoGroup[Self]()

        def _watch_second(
            mut cio: Self,
            var args: Tuple[Int32, StopToken],
        ) raises IoError {var ss_ptr}:
            try:
                cio.io_poll_readable(args[0], stop_token=args[1])
            except err:
                if err != IoError.STOPPED and err != IoError.CANCELED:
                    _ = ss_ptr[].request_stop(cio.worker())
                    raise err
            _ = ss_ptr[].request_stop(cio.worker())

        grp.spawn(self, (fd1, tok1^), _watch_second)
        var first_err = IoError.OK
        try:
            self.io_poll_readable(fd0, stop_token=tok0)
        except err:
            if err != IoError.STOPPED and err != IoError.CANCELED:
                first_err = err
        _ = ss_ptr[].request_stop(self.worker())
        grp.join_all(self)
        _ = grp^
        _ = ss
        if first_err != IoError.OK:
            raise first_err

    def io_recv_with(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        """Unified `recv` with optional `timeout` and cooperative `stop_token`.
        """
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if case .some(dur) = timeout:
            if not stop_token.stop_possible():
                return self.io_recv_timeout(fd, buf, length, dur.as_ns())
            self.io_poll_readable(fd, timeout, stop_token)
            return self.io_recv(fd, buf, length)
        if stop_token.stop_possible():
            return self.io_recv_stoppable(fd, buf, length, stop_token)
        return self.io_recv(fd, buf, length)

    def io_send_with(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        """Unified `send` with optional `timeout` and cooperative `stop_token`.
        """
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if case .some(dur) = timeout:
            if not stop_token.stop_possible():
                return self.io_send_timeout(fd, buf, length, dur.as_ns())
            self.io_poll_writable(fd, timeout, stop_token)
            return self.io_send(fd, buf, length)
        if stop_token.stop_possible():
            return self.io_send_stoppable(fd, buf, length, stop_token)
        return self.io_send(fd, buf, length)

    def io_writev_with(
        mut self,
        fd: Int32,
        iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
        iovcnt: Int,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        """Unified `writev` with optional `timeout` and cooperative `stop_token`.
        """
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if Bool(timeout) or stop_token.stop_possible():
            self.io_poll_writable(fd, timeout, stop_token)
        return self.io_writev(fd, iov, iovcnt)

    def io_connect_with(
        mut self,
        fd: Int32,
        addr_ptr: ImmOpaquePointer[_],
        addr_len: UInt32,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError:
        """Unified `connect` with optional `timeout` and cooperative `stop_token`.
        """
        if stop_token.stop_requested():
            raise IoError.STOPPED
        _ = timeout
        self.io_connect(fd, addr_ptr, addr_len)

    def io_sleep_with(
        mut self,
        duration: Duration,
        stop_token: StopToken = StopToken(),
    ) raises IoError:
        """Unified stoppable sleep for `duration`."""
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if stop_token.stop_possible():
            _ = self.async_op_stoppable(
                SleepSender(duration.as_ns()), stop_token
            )
            return
        self.io_sleep_ns(duration.as_ns())

    def io_recv_timeout(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        timeout_ns: UInt64,
    ) raises IoError -> Int:
        raise IoError.NOT_SUPPORTED

    def io_accept_stoppable(
        mut self, listen_fd: Int32, stop_token: StopToken
    ) raises IoError -> Int32:
        raise IoError.NOT_SUPPORTED

    def io_send_timeout(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
        timeout_ns: UInt64,
    ) raises IoError -> Int:
        raise IoError.NOT_SUPPORTED

    def io_recv_buffered_timeout(
        mut self, fd: Int32, bgid: UInt16, timeout_ns: UInt64
    ) raises IoError -> BufLease:
        raise IoError.NOT_SUPPORTED

    def io_recv_buffered_stoppable(
        mut self, fd: Int32, bgid: UInt16, stop_token: StopToken
    ) raises IoError -> BufLease:
        raise IoError.NOT_SUPPORTED

    def io_recv_buffered_timeout_stoppable(
        mut self,
        fd: Int32,
        bgid: UInt16,
        timeout_ns: UInt64,
        stop_token: StopToken,
    ) raises IoError -> BufLease:
        raise IoError.NOT_SUPPORTED

    @inline(.always)
    def io_shutdown(mut self, fd: Int32, how: Int32) raises IoError:
        _posix_shutdown(fd, how)

    @inline(.always)
    def io_local_addr(
        mut self, fd: Int32
    ) raises IoError -> Tuple[sockaddr_storage, UInt32]:
        return _posix_local_addr(fd)

    @inline(.always)
    def io_peer_addr(
        mut self, fd: Int32
    ) raises IoError -> Tuple[sockaddr_storage, UInt32]:
        return _posix_peer_addr(fd)

    @inline(.always)
    def io_udp_unbound(mut self) raises IoError -> Int32:
        return _posix_udp_unbound()

    @inline(.always)
    def io_udp_unbound_family(mut self, family: Int32) raises IoError -> Int32:
        if family == Int32(AF_INET):
            return self.io_udp_unbound()
        if self.io_is_simulated():
            if family == Int32(AF_INET6):
                var any6 = Array[UInt8, 16](fill=UInt8(0))
                var sa6 = make_sockaddr_in6(any6, UInt16(0))
                var storage = sockaddr_storage()
                Pointer(to=storage).unsafe_bitcast[sockaddr_in6]().unsafe_write(
                    sa6^
                )
                var bound = self.io_udp_bind(
                    storage, UInt32(size_of[sockaddr_in6]()), False
                )
                return bound[0]
            raise IoError.NOT_SUPPORTED
        return _posix_udp_unbound(c_int(family))

    @inline(.always)
    def io_udp_bind(
        mut self,
        addr_storage: sockaddr_storage,
        addr_len: UInt32,
        reuse_port: Bool = False,
    ) raises IoError -> Tuple[Int32, sockaddr_storage, UInt32]:
        return _posix_udp_bind(addr_storage, addr_len, reuse_port)

    def io_recv_from(
        mut self,
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
    ) raises IoError -> Int:
        """Async `recvmsg` datagram receive (default: nonblocking POSIX fallback).
        """
        if self.io_is_simulated():
            raise IoError.NOT_SUPPORTED
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var sys_fd = c_int(fd)
            var spins = 0
            while True:
                var n = recvmsg(sys_fd, msg, 0)
                if n >= 0:
                    return n
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block():
                    if self.supports_concurrency():
                        try:
                            self.io_poll_readable(fd)
                        except perr:
                            if perr == IoError.NOT_SUPPORTED:
                                if spins < 4:
                                    self.io_yield()
                                else:
                                    self.io_sleep_ns(UInt64(50_000))
                                spins += 1
                            else:
                                raise perr
                    else:
                        _wait_fd_poll(sys_fd, _POLLIN)
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_send_to(
        mut self,
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
    ) raises IoError -> Int:
        """Async `sendmsg` datagram send (default: nonblocking POSIX fallback).
        """
        if self.io_is_simulated():
            raise IoError.NOT_SUPPORTED
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var sys_fd = c_int(fd)
            var spins = 0
            while True:
                var n = sendmsg(sys_fd, msg, _EAGER_SEND_FLAGS)
                if n >= 0:
                    return n
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block():
                    if self.supports_concurrency():
                        try:
                            self.io_poll_writable(fd)
                        except perr:
                            if perr == IoError.NOT_SUPPORTED:
                                if spins < 4:
                                    self.io_yield()
                                else:
                                    self.io_sleep_ns(UInt64(50_000))
                                spins += 1
                            else:
                                raise perr
                    else:
                        _wait_fd_poll(sys_fd, _POLLOUT)
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_recv_from_timeout(
        mut self,
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        timeout_ns: UInt64,
    ) raises IoError -> Int:
        """Async `recvmsg` with deadline (default: cooperative deadline fallback).
        """
        if self.io_is_simulated():
            raise IoError.NOT_SUPPORTED
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var sys_fd = c_int(fd)
            var start_ns = self.worker().now_ns()
            var end_ns = start_ns + timeout_ns
            var elapsed_ns: UInt64 = 0
            while True:
                var n = recvmsg(sys_fd, msg, 0)
                if n >= 0:
                    return n
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block():
                    if self.supports_concurrency():
                        var now = self.worker().now_ns()
                        if now >= end_ns or elapsed_ns >= timeout_ns:
                            raise IoError.TIMED_OUT
                        var rem = end_ns - now
                        try:
                            self.io_poll_readable(
                                fd, Optional(Duration.from_ns(rem))
                            )
                        except perr:
                            if perr == IoError.NOT_SUPPORTED:
                                var step = rem if rem < UInt64(
                                    250_000
                                ) else UInt64(250_000)
                                self.io_sleep_ns(step)
                                elapsed_ns += step
                            else:
                                raise perr
                    else:
                        var ms = Int(timeout_ns // UInt64(1_000_000))
                        if timeout_ns > 0 and ms == 0:
                            ms = 1
                        if not _wait_fd_poll_timeout(
                            sys_fd, _POLLIN, c_int(ms)
                        ):
                            raise IoError.TIMED_OUT
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_recv_from_stoppable(
        mut self,
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        stop_token: StopToken,
    ) raises IoError -> Int:
        """Async `recvmsg` cancellable via `StopToken`."""
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if self.io_is_simulated():
            raise IoError.NOT_SUPPORTED
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var sys_fd = c_int(fd)
            var spins = 0
            while True:
                if stop_token.stop_requested():
                    raise IoError.STOPPED
                var n = recvmsg(sys_fd, msg, 0)
                if n >= 0:
                    return n
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block():
                    if self.supports_concurrency():
                        try:
                            self.io_poll_readable(fd, None, stop_token)
                        except perr:
                            if perr == IoError.NOT_SUPPORTED:
                                if spins < 4:
                                    self.io_yield()
                                else:
                                    self.io_sleep_ns(UInt64(50_000))
                                spins += 1
                            else:
                                raise perr
                    else:
                        _ = _wait_fd_poll_timeout(sys_fd, _POLLIN, c_int(10))
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_pipe_read(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
    ) raises IoError -> Int:
        """Async non-blocking POSIX pipe `read`."""
        if self.io_is_simulated():
            raise IoError.NOT_SUPPORTED
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var sys_fd = c_int(fd)
            var spins = 0
            while True:
                var n = _traits_pipe_read(
                    sys_fd, buf.unsafe_bitcast[NoneType](), length
                )
                if n >= 0:
                    return n
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block():
                    if self.supports_concurrency():
                        try:
                            self.io_poll_readable(fd)
                        except perr:
                            if perr == IoError.NOT_SUPPORTED:
                                if spins < 4:
                                    self.io_yield()
                                else:
                                    self.io_sleep_ns(UInt64(50_000))
                                spins += 1
                            else:
                                raise perr
                    else:
                        _wait_fd_poll(sys_fd, _POLLIN)
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_pipe_write(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Int:
        """Async non-blocking POSIX pipe `write`."""
        if self.io_is_simulated():
            raise IoError.NOT_SUPPORTED
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var sys_fd = c_int(fd)
            var raw_buf = buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
            var spins = 0
            while True:
                var n = _traits_pipe_write(
                    sys_fd, raw_buf.unsafe_bitcast[NoneType](), length
                )
                if n >= 0:
                    return n
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block():
                    if self.supports_concurrency():
                        try:
                            self.io_poll_writable(fd)
                        except perr:
                            if perr == IoError.NOT_SUPPORTED:
                                if spins < 4:
                                    self.io_yield()
                                else:
                                    self.io_sleep_ns(UInt64(50_000))
                                spins += 1
                            else:
                                raise perr
                    else:
                        _wait_fd_poll(sys_fd, _POLLOUT)
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    @inline(.always)
    def io_is_simulated(self) -> Bool:
        return False

    def io_sim_dns_lookup(
        mut self, host: String
    ) raises IoError -> Tuple[List[String], UInt16]:
        """Consults `SimProactor` virtual DNS table when simulated (`6.3`)."""
        raise IoError.NOT_SUPPORTED

    @inline(.always)
    def scope[
        io_origin: MutOrigin, //
    ](
        ref[io_origin] self,
        max_concurrency: Int = 0,
        fail_fast: Bool = True,
        out scoped: ScopedIoGroup[io_origin=io_origin, I=Self],
    ):
        """Creates a linear structured-concurrency nursery (`with io.scope() as grp:`).
        """
        scoped = ScopedIoGroup[io_origin=io_origin, I=Self](
            self, max_concurrency, fail_fast
        )


# ===-----------------------------------------------------------------------===#
# Shared Sender -> WaitNode Receiver Bridge
# ===-----------------------------------------------------------------------===#


struct _WaitOpState[V: Movable, E: Movable & Deinitable](not Movable):
    var wait_node: WaitNode
    var value: MaybeUninit[Self.V]
    var err: MaybeUninit[Self.E]
    var has_value: Bool
    var has_err: Bool
    var stopped: Bool

    def __init__(out self):
        self.wait_node = WaitNode()
        self.value = MaybeUninit[Self.V]()
        self.err = MaybeUninit[Self.E]()
        self.has_value = False
        self.has_err = False
        self.stopped = False

    def take_or_raise(mut self) raises IoError -> Self.V:
        if self.has_err:
            self.has_err = False
            var err_val = self.err.unsafe_ptr().unsafe_take_pointee()
            comptime if Self.E == IoError:
                var io_err = (
                    Pointer(to=err_val)
                    .unsafe_bitcast[IoError]()
                    .unsafe_take_pointee()
                )
                forget_deinit(err_val^)
                raise io_err
            else:
                raise IoError.IO
        if self.stopped:
            raise IoError.STOPPED
        self.has_value = False
        return self.value.unsafe_ptr().unsafe_take_pointee()

    def __deinit__(deinit self):
        if self.has_value:
            comptime if conforms_to(Self.V, Deinitable):
                self.value.unsafe_ptr().unsafe_bitcast[
                    downcast[Self.V, Deinitable]
                ]().unsafe_deinit_pointee()
        if self.has_err:
            self.err.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.value^)
        forget_deinit(self.err^)


struct _WaitOpReceiver[V: Movable, E: Movable & Deinitable](Receiver):
    var state: MutPointer[
        _WaitOpState[Self.V, Self.E], MutUnsafeUntrackedOrigin
    ]

    def __init__(
        out self,
        state: MutPointer[
            _WaitOpState[Self.V, Self.E], MutUnsafeUntrackedOrigin
        ],
    ):
        self.state = state

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        comptime if Self.V == NoneType and T == type_of(None):
            forget_deinit(value^)
            self.state[].value.unsafe_ptr().unsafe_write(
                rebind_var[Self.V](NoneType())
            )
        else:
            comptime assert T == Self.V, "WaitOpReceiver value type mismatch"
            self.state[].value.unsafe_ptr().unsafe_write(
                rebind_var[Self.V](value^)
            )
        self.state[].has_value = True
        self.state[].wait_node.notify_done(worker, Int64(0), Int32(0))

    def set_error[
        ErrT: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: ErrT):
        comptime assert ErrT == Self.E, "WaitOpReceiver error type mismatch"
        self.state[].err.unsafe_ptr().unsafe_write(rebind_var[Self.E](err^))
        self.state[].has_err = True
        self.state[].wait_node.notify_done(worker, Int64(0), Int32(-1))

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self.state[].stopped = True
        self.state[].wait_node.notify_done(
            worker, Int64(0), IoError.STOPPED.code
        )


struct _EagerWaitOpReceiver[V: Movable, E: Movable & Deinitable](
    Receiver, StopTokenProvider
):
    """Receiver for `EagerIo.async_op` supplying a pre-stopped `StopToken`.

    Pure synchronous senders (`Just`, `Then(Just, ...)`, `JustError`) ignore
    the token and complete inline, while any nested `StopAwareSender` observes
    `stop_requested() == True` before touching a proactor or timer wheel and
    completes cleanly with `set_stopped` (preventing stack UAF on unwind).
    """

    var state: MutPointer[
        _WaitOpState[Self.V, Self.E], MutUnsafeUntrackedOrigin
    ]
    var stop_token: StopToken

    def __init__(
        out self,
        state: MutPointer[
            _WaitOpState[Self.V, Self.E], MutUnsafeUntrackedOrigin
        ],
        stop_token: StopToken,
    ):
        self.state = state
        self.stop_token = stop_token.copy()

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        comptime if Self.V == NoneType and T == type_of(None):
            forget_deinit(value^)
            self.state[].value.unsafe_ptr().unsafe_write(
                rebind_var[Self.V](NoneType())
            )
        else:
            comptime assert (
                T == Self.V
            ), "EagerWaitOpReceiver value type mismatch"
            self.state[].value.unsafe_ptr().unsafe_write(
                rebind_var[Self.V](value^)
            )
        self.state[].has_value = True
        self.state[].wait_node.notify_done(worker, Int64(0), Int32(0))

    def set_error[
        ErrT: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: ErrT):
        comptime assert (
            ErrT == Self.E
        ), "EagerWaitOpReceiver error type mismatch"
        self.state[].err.unsafe_ptr().unsafe_write(rebind_var[Self.E](err^))
        self.state[].has_err = True
        self.state[].wait_node.notify_done(worker, Int64(0), Int32(-1))

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self.state[].stopped = True
        self.state[].wait_node.notify_done(
            worker, Int64(0), IoError.STOPPED.code
        )

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        return self.stop_token.copy()


# ===-----------------------------------------------------------------------===#
# EagerIo (Synchronous POSIX / No-Concurrency Capability)
# ===-----------------------------------------------------------------------===#


comptime _EAGER_SEND_FLAGS: c_int = (
    c_int(0) if CompilationTarget.is_macos() else MSG_NOSIGNAL
)
comptime _POLLIN: Int16 = 0x0001
comptime _POLLOUT: Int16 = 0x0004


@fieldwise_init
struct _PollFd(Defaultable, TrivialRegisterPassable):
    var fd: c_int
    var events: Int16
    var revents: Int16

    def __init__(out self):
        self.fd = 0
        self.events = 0
        self.revents = 0


def _wait_fd_poll(fd: c_int, events: Int16) raises IoError:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var pfd = _PollFd(fd, events, Int16(0))
        while True:
            var ptr = Pointer(to=pfd).unsafe_bitcast[NoneType]()
            var rc: c_int
            comptime if CompilationTarget.is_macos():
                rc = external_call["poll", c_int](ptr, c_uint(1), c_int(-1))
            else:
                rc = external_call["poll", c_int](ptr, c_size_t(1), c_int(-1))
            _ = pfd
            if rc > 0:
                return
            if rc == 0:
                continue
            var err = IoError.from_errno(errno_val())
            if err == IoError.INTR:
                continue
            raise err
    else:
        raise IoError.NOT_SUPPORTED


def _wait_two_fds_poll(fd0: c_int, fd1: c_int, events: Int16) raises IoError:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var pfds: Array[_PollFd, 2] = [
            _PollFd(fd0, events, Int16(0)),
            _PollFd(fd1, events, Int16(0)),
        ]
        while True:
            var ptr = pfds.unsafe_ptr().unsafe_bitcast[NoneType]()
            var rc: c_int
            comptime if CompilationTarget.is_macos():
                rc = external_call["poll", c_int](ptr, c_uint(2), c_int(-1))
            else:
                rc = external_call["poll", c_int](ptr, c_size_t(2), c_int(-1))
            _ = pfds
            if rc > 0:
                return
            if rc == 0:
                continue
            var err = IoError.from_errno(errno_val())
            if err == IoError.INTR:
                continue
            raise err
    else:
        raise IoError.NOT_SUPPORTED


def _wait_fd_poll_timeout(
    fd: c_int, events: Int16, timeout_ms: c_int
) raises IoError -> Bool:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var pfd = _PollFd(fd, events, Int16(0))
        while True:
            var ptr = Pointer(to=pfd).unsafe_bitcast[NoneType]()
            var rc: c_int
            comptime if CompilationTarget.is_macos():
                rc = external_call["poll", c_int](ptr, c_uint(1), timeout_ms)
            else:
                rc = external_call["poll", c_int](ptr, c_size_t(1), timeout_ms)
            _ = pfd
            if rc > 0:
                return True
            if rc == 0:
                return False
            var err = IoError.from_errno(errno_val())
            if err == IoError.INTR:
                continue
            raise err
    else:
        raise IoError.NOT_SUPPORTED


struct EagerIo(Io, not Movable):
    """Synchronous `Io` backend; raises `IoError.CONCURRENCY_UNAVAILABLE` on `concurrent`.
    """

    comptime Fd = Int32

    var _now_ns: UInt64
    var _wh: WorkerHandle
    var _pin: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]

    def __init__(out self):
        self._now_ns = 0
        self._wh = WorkerHandle.standalone(
            MutPointer[UInt64, MutUnsafeUntrackedOrigin](unsafe_from_address=8),
            UInt16(0),
        )
        self._pin = None

    @inline(.always)
    def _ensure_pinned(mut self):
        if not Bool(self._pin):
            self._pin = (
                Pointer(to=self)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            self._wh = WorkerHandle.standalone(
                Pointer(to=self._now_ns).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ](),
                UInt16(0),
            )

    def worker[
        self_origin: MutOrigin
    ](ref[self_origin] self) -> ref[self_origin] WorkerHandle:
        return self._wh

    @inline(.always)
    def supports_concurrency(self) -> Bool:
        return False

    def async_op[S: Sender](mut self, var sender: S) raises IoError -> S.Value:
        comptime if conforms_to(S, StopAwareSender):
            var s_box = MaybeUninit[S](sender^)
            comptime if conforms_to(S, Deinitable):
                s_box.unsafe_ptr().unsafe_bitcast[
                    downcast[S, Deinitable]
                ]().unsafe_deinit_pointee()
            forget_deinit(s_box^)
            raise IoError.CONCURRENCY_UNAVAILABLE
        self._ensure_pinned()
        var stop_src = StopSource()
        _ = stop_src.request_stop(self._wh)
        var state = _WaitOpState[S.Value, S.Error]()
        var state_ptr = Pointer(to=state).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var op = sender^.connect(
            _EagerWaitOpReceiver[S.Value, S.Error](state_ptr, stop_src.token())
        )
        op.start(self._wh)
        if not state.wait_node.is_done() or state.stopped:
            _ = op
            _ = state
            _ = stop_src
            raise IoError.CONCURRENCY_UNAVAILABLE
        var res = state.take_or_raise()
        _ = op
        _ = state
        _ = stop_src
        return res^

    def async_run[F: def(mut Self) -> None](mut self, var f: F):
        self._ensure_pinned()
        f(self)

    def async_run[
        F: def(mut Self) raises IoError -> None
    ](mut self, var f: F) raises IoError:
        self._ensure_pinned()
        f(self)

    def concurrent[F: def(mut Self) -> None](mut self, var f: F) raises IoError:
        raise IoError.CONCURRENCY_UNAVAILABLE

    def concurrent[
        F: def(mut Self) raises IoError -> None
    ](mut self, var f: F) raises IoError:
        raise IoError.CONCURRENCY_UNAVAILABLE

    def io_shard_slab_ptr(
        mut self,
    ) -> Optional[MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]]:
        return None

    def io_spawn_raw(
        mut self,
        entry: IoSpawnEntryFn,
        arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        done_node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
    ) raises IoError:
        raise IoError.CONCURRENCY_UNAVAILABLE

    def io_await_wait_node(
        mut self, node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin]
    ) raises IoError:
        if not node[].is_done():
            raise IoError.CONCURRENCY_UNAVAILABLE

    def io_yield(mut self) raises IoError:
        pass

    def io_accept(mut self, listen_fd: Int32) raises IoError -> Int32:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            while True:
                var rc = accept(c_int(listen_fd), None, None)
                if rc >= 0:
                    return Int32(rc)
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block():
                    _wait_fd_poll(c_int(listen_fd), _POLLIN)
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_connect(
        mut self,
        fd: Int32,
        addr_ptr: ImmOpaquePointer[_],
        addr_len: UInt32,
    ) raises IoError:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var raw_addr = addr_ptr.unsafe_origin_cast[
                ImmUnsafeUntrackedOrigin
            ]()
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](raw_addr)
            while True:
                var rc = connect(c_int(fd), raw_addr, c_uint(addr_len))
                if rc == 0:
                    return
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block() or err == IoError.INPROGRESS:
                    _wait_fd_poll(c_int(fd), _POLLOUT)
                    var so_err = c_int(0)
                    var so_len = c_uint(size_of[c_int]())
                    var g_rc = getsockopt(
                        c_int(fd),
                        SOL_SOCKET,
                        SO_ERROR,
                        Pointer(to=so_err).unsafe_bitcast[NoneType](),
                        Pointer(to=so_len),
                    )
                    if g_rc < 0:
                        raise IoError.from_errno(errno_val())
                    if so_err != 0:
                        raise IoError.from_errno(so_err)
                    return
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_recv(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
    ) raises IoError -> Int:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](buf)
            while True:
                var n = recv(
                    c_int(fd), buf.unsafe_bitcast[NoneType](), length, 0
                )
                if n >= 0:
                    inlined_assembly[
                        "",
                        NoneType,
                        constraints="r,~{memory}",
                        has_side_effect=True,
                    ](buf)
                    return n
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block():
                    _wait_fd_poll(c_int(fd), _POLLIN)
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_recv_buffered(
        mut self, fd: Int32, bgid: UInt16
    ) raises IoError -> BufLease:
        raise IoError.NOT_SUPPORTED

    def io_send(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Int:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var raw_buf = buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](raw_buf)
            while True:
                var n = send(
                    c_int(fd),
                    raw_buf.unsafe_bitcast[NoneType](),
                    length,
                    _EAGER_SEND_FLAGS,
                )
                if n >= 0:
                    return n
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block():
                    _wait_fd_poll(c_int(fd), _POLLOUT)
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_writev(
        mut self,
        fd: Int32,
        iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
        iovcnt: Int,
    ) raises IoError -> Int:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](iov)
            while True:
                var n = writev(c_int(fd), iov, c_int(iovcnt))
                if n >= 0:
                    return n
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block():
                    _wait_fd_poll(c_int(fd), _POLLOUT)
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_readv(
        mut self,
        fd: Int32,
        iov: MutPointer[iovec, MutUnsafeUntrackedOrigin],
        iovcnt: Int,
    ) raises IoError -> Int:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](iov)
            while True:
                var n = readv(c_int(fd), iov, c_int(iovcnt))
                if n >= 0:
                    return n
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block():
                    _wait_fd_poll(c_int(fd), _POLLIN)
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_send_stoppable(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Int:
        if stop_token.stop_requested():
            raise IoError.STOPPED
        return self.io_send(fd, buf, length)

    def io_recv_stoppable(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Int:
        if stop_token.stop_requested():
            raise IoError.STOPPED
        return self.io_recv(fd, buf, length)

    def io_wait_pid(mut self, pid: Int32) raises IoError:
        raise IoError.NOT_SUPPORTED

    def io_wait_pid_stoppable(
        mut self, pid: Int32, stop_token: StopToken
    ) raises IoError:
        if stop_token.stop_requested():
            raise IoError.STOPPED
        raise IoError.NOT_SUPPORTED

    @inline(.always)
    def io_recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        pass

    @inline(.always)
    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        pass

    def io_file_read(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        offset: Int64,
    ) raises IoError -> Int:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](buf)
            while True:
                var n = pread(
                    c_int(fd), buf.unsafe_bitcast[NoneType](), length, offset
                )
                if n >= 0:
                    inlined_assembly[
                        "",
                        NoneType,
                        constraints="r,~{memory}",
                        has_side_effect=True,
                    ](buf)
                    return n
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_file_write(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
        offset: Int64,
    ) raises IoError -> Int:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var raw_buf = buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](raw_buf)
            while True:
                var n = pwrite(
                    c_int(fd),
                    raw_buf.unsafe_bitcast[NoneType](),
                    length,
                    offset,
                )
                if n >= 0:
                    return n
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_fsync(mut self, fd: Int32, full_sync: Bool) raises IoError:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            while True:
                var rc = f_fullfsync(c_int(fd)) if full_sync else fsync(
                    c_int(fd)
                )
                if rc == 0:
                    return
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_close(mut self, fd: Int32) raises IoError:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var rc = close(c_int(fd))
            if rc != 0:
                raise IoError.from_errno(errno_val())
        else:
            raise IoError.NOT_SUPPORTED

    def io_sleep_ns(mut self, delay_ns: UInt64) raises IoError:
        raise IoError.CONCURRENCY_UNAVAILABLE

    @inline(.always)
    def io_now_ns(mut self) -> UInt64:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            return clock_gettime_nsec_np(CLOCK_MONOTONIC)
        else:
            return 0

    @inline(.always)
    def io_wall_now_ns(mut self) -> UInt64:
        """Returns Unix epoch wall-clock time in nanoseconds (virtual under `SimProactor`).
        """
        return WallClock.now_unix_ns()

    def io_fill_random(mut self, buf: Span[mut=True, UInt8, _]) raises IoError:
        """Fills `buf` with cryptographically secure random bytes (deterministic PRNG under `SimProactor`).
        """
        _sys_fill_random(buf)

    def io_try_recv(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
    ) raises IoError -> Int:
        """Non-blocking single `recv` probe (`>0` bytes, `0` EOF, or raises `IoError.AGAIN`).
        """
        if fd < 0:
            raise IoError.BADF
        if length <= 0:
            return 0
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            while True:
                var n = recv(
                    c_int(fd),
                    buf.unsafe_bitcast[NoneType](),
                    length,
                    MSG_DONTWAIT,
                )
                if n >= 0:
                    return n
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_poll_readable(
        mut self,
        fd: Int32,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError:
        """Waits until `fd` is readable (or EOF/error) without consuming bytes.
        """
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if self.io_is_simulated():
            raise IoError.NOT_SUPPORTED
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            if case .some(dur) = timeout:
                var ms = Int(dur.as_ms())
                if dur.as_ns() > 0 and ms == 0:
                    ms = 1
                if not _wait_fd_poll_timeout(c_int(fd), _POLLIN, c_int(ms)):
                    raise IoError.TIMED_OUT
            else:
                _wait_fd_poll(c_int(fd), _POLLIN)
        else:
            raise IoError.NOT_SUPPORTED

    def io_poll_writable(
        mut self,
        fd: Int32,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError:
        """Waits until `fd` is writable without transferring bytes."""
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if self.io_is_simulated():
            raise IoError.NOT_SUPPORTED
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            if case .some(dur) = timeout:
                var ms = Int(dur.as_ms())
                if dur.as_ns() > 0 and ms == 0:
                    ms = 1
                if not _wait_fd_poll_timeout(c_int(fd), _POLLOUT, c_int(ms)):
                    raise IoError.TIMED_OUT
            else:
                _wait_fd_poll(c_int(fd), _POLLOUT)
        else:
            raise IoError.NOT_SUPPORTED

    def io_wait_readable_either(
        mut self, fd0: Int32, fd1: Int32
    ) raises IoError:
        """Waits until either `fd0` or `fd1` becomes readable (event-driven)."""
        if not self.supports_concurrency():
            _wait_two_fds_poll(c_int(fd0), c_int(fd1), _POLLIN)
            return
        var ss = StopSource()
        var tok0 = ss.token()
        var tok1 = ss.token()
        var ss_ptr = Pointer(to=ss).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var grp = IoGroup[Self]()

        def _watch_second(
            mut cio: Self,
            var args: Tuple[Int32, StopToken],
        ) raises IoError {var ss_ptr}:
            try:
                cio.io_poll_readable(args[0], stop_token=args[1])
            except err:
                if err != IoError.STOPPED and err != IoError.CANCELED:
                    _ = ss_ptr[].request_stop(cio.worker())
                    raise err
            _ = ss_ptr[].request_stop(cio.worker())

        grp.spawn(self, (fd1, tok1^), _watch_second)
        var first_err = IoError.OK
        try:
            self.io_poll_readable(fd0, stop_token=tok0)
        except err:
            if err != IoError.STOPPED and err != IoError.CANCELED:
                first_err = err
        _ = ss_ptr[].request_stop(self.worker())
        grp.join_all(self)
        _ = grp^
        _ = ss
        if first_err != IoError.OK:
            raise first_err

    def io_recv_with(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        """Unified `recv` with optional `timeout` and cooperative `stop_token`.
        """
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if case .some(dur) = timeout:
            if not stop_token.stop_possible():
                return self.io_recv_timeout(fd, buf, length, dur.as_ns())
            self.io_poll_readable(fd, timeout, stop_token)
            return self.io_recv(fd, buf, length)
        if stop_token.stop_possible():
            return self.io_recv_stoppable(fd, buf, length, stop_token)
        return self.io_recv(fd, buf, length)

    def io_send_with(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        """Unified `send` with optional `timeout` and cooperative `stop_token`.
        """
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if case .some(dur) = timeout:
            if not stop_token.stop_possible():
                return self.io_send_timeout(fd, buf, length, dur.as_ns())
            self.io_poll_writable(fd, timeout, stop_token)
            return self.io_send(fd, buf, length)
        if stop_token.stop_possible():
            return self.io_send_stoppable(fd, buf, length, stop_token)
        return self.io_send(fd, buf, length)

    def io_writev_with(
        mut self,
        fd: Int32,
        iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
        iovcnt: Int,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        """Unified `writev` with optional `timeout` and cooperative `stop_token`.
        """
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if Bool(timeout) or stop_token.stop_possible():
            self.io_poll_writable(fd, timeout, stop_token)
        return self.io_writev(fd, iov, iovcnt)

    def io_connect_with(
        mut self,
        fd: Int32,
        addr_ptr: ImmOpaquePointer[_],
        addr_len: UInt32,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError:
        """Unified `connect` with optional `timeout` and cooperative `stop_token`.
        """
        if stop_token.stop_requested():
            raise IoError.STOPPED
        _ = timeout
        self.io_connect(fd, addr_ptr, addr_len)

    def io_sleep_with(
        mut self,
        duration: Duration,
        stop_token: StopToken = StopToken(),
    ) raises IoError:
        """Unified stoppable sleep for `duration`."""
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if stop_token.stop_possible():
            _ = self.async_op_stoppable(
                SleepSender(duration.as_ns()), stop_token
            )
            return
        self.io_sleep_ns(duration.as_ns())

    def io_blocking(
        mut self,
        work_fn: BlockingWorkFn,
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ) raises IoError -> Int32:
        var res = work_fn(ctx)
        if res < 0:
            raise IoError(res)
        return res

    def io_openat(
        mut self, path: String, flags: c_int, mode: c_int = 0o644
    ) raises IoError -> Int32:
        return self.io_file_open(path, flags, mode)

    def io_openat(
        mut self,
        dirfd: Int32,
        rel_path: String,
        flags: c_int,
        mode: c_int = 0o644,
    ) raises IoError -> Int32:
        """Opens `rel_path` relative to directory descriptor `dirfd` (`O_NOFOLLOW`/`O_DIRECTORY`).
        """
        return _posix_file_openat(dirfd, rel_path, flags, mode)

    def io_fstat(mut self, fd: Int32) raises IoError -> ProactorFileStat:
        """Queries file metadata for an already-open descriptor `fd`."""
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var st = stat_t()
            while True:
                var rc = posix_fstat(c_int(fd), Pointer(to=st))
                if rc == 0:
                    return ProactorFileStat(
                        st.st_mode(),
                        st.st_size(),
                        st.st_ino(),
                        st.st_mtime_sec(),
                        st.st_mtime_nsec(),
                    )
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_canonicalize(mut self, path: String) raises IoError -> String:
        """Resolves a canonical filesystem path (off-reactor via `io_blocking` when supported).
        """
        return _traits_canonicalize_sync(path)

    def io_statx(
        mut self, path: String, follow_symlinks: Bool = True
    ) raises IoError -> ProactorFileStat:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var st = stat_t()
            var st_ptr = Pointer(to=st).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            while True:
                var rc = stat(path, st_ptr) if follow_symlinks else lstat(
                    path, st_ptr
                )
                if rc == 0:
                    var out = ProactorFileStat(
                        st.st_mode(),
                        st.st_size(),
                        st.st_ino(),
                        st.st_mtime_sec(),
                        st.st_mtime_nsec(),
                    )
                    _ = st
                    return out
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                _ = st
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_mkdirat(mut self, path: String, mode: c_int = 0o755) raises IoError:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            while True:
                var rc = mkdir(path, Int(mode))
                if rc == 0:
                    return
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_unlinkat(
        mut self, path: String, is_dir: Bool = False
    ) raises IoError:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            while True:
                var rc = rmdir(path) if is_dir else unlink(path)
                if rc == 0:
                    return
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_unlinkat(
        mut self, dirfd: Int32, rel_path: String, is_dir: Bool = False
    ) raises IoError:
        """Unlinks `rel_path` relative to directory descriptor `dirfd`."""
        _posix_unlinkat(dirfd, rel_path, is_dir)

    def io_renameat(mut self, src: String, dst: String) raises IoError:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            while True:
                var rc = rename(src, dst)
                if rc == 0:
                    return
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_ftruncate(mut self, fd: Int32, size: Int64) raises IoError:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            while True:
                var rc = ftruncate(c_int(fd), size)
                if rc == 0:
                    return
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_read_dir(mut self, path: String) raises IoError -> List[String]:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var out = List[String]()
            var ctx = _TraitsReadDirCtx(
                path,
                Pointer(to=out).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            )
            var ctx_ptr = (
                Pointer(to=ctx)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            var rc = _traits_read_dir_cb(ctx_ptr)
            _ = ctx
            if rc < 0:
                raise IoError(rc)
            return out^
        else:
            raise IoError.NOT_SUPPORTED


# ===-----------------------------------------------------------------------===#
# ProactorIo[P: Proactor] (Layer-0 Reactor-Backed Capability)
# ===-----------------------------------------------------------------------===#


def _proactor_io_complete_cb(
    hdr_ptr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    """Completes a `ProactorIo` `WaitNode`, deferring `SEND_ZC` until `F_NOTIF`.
    """
    var node_ptr = hdr_ptr.unsafe_bitcast[WaitNode]()
    if (flags & IORING_CQE_F_NOTIF) != 0:
        if node_ptr[].header.state != OpStateCode.WAIT_NOTIF:
            node_ptr[].header.res = res
        node_ptr[].header.flags = flags
        node_ptr[].header.state = OpStateCode.DONE
    else:
        node_ptr[].header.res = res
        node_ptr[].header.flags = flags
        if (
            node_ptr[].header.op_kind == OpKind.SEND_ZC
            and (flags & IORING_CQE_F_MORE) != 0
        ):
            node_ptr[].header.state = OpStateCode.WAIT_NOTIF
            return
        node_ptr[].header.state = OpStateCode.DONE
    var final_res = node_ptr[].header.res
    node_ptr[].result = Int64(final_res)
    node_ptr[].err_code = final_res if final_res < 0 else Int32(0)
    node_ptr[].mark_done()


struct _ProactorTaskNode(not Movable):
    var header: IntrusiveOpHeader
    var entry: IoSpawnEntryFn
    var arg: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var io_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var done_node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin]
    var slab_ptr: Optional[
        MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]
    ]

    def __init__(
        out self,
        entry: IoSpawnEntryFn,
        arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        io_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        done_node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
        slab_ptr: Optional[
            MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]
        ] = None,
    ):
        self.header = IntrusiveOpHeader(OpKind.TASK, _proactor_task_cb)
        self.entry = entry
        self.arg = arg
        self.io_ptr = io_ptr
        self.done_node = done_node
        self.slab_ptr = slab_ptr


def _proactor_task_cb(
    hdr_ptr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var task_ptr = hdr_ptr.unsafe_bitcast[_ProactorTaskNode]()
    var entry = task_ptr[].entry
    var arg = task_ptr[].arg
    var io_ptr = task_ptr[].io_ptr
    var dn = task_ptr[].done_node
    var slab_opt = task_ptr[].slab_ptr
    _free_group_box_mem(task_ptr, slab_opt)
    entry(io_ptr, arg)
    dn[].notify_done(worker, Int64(0), Int32(0))


def _shard_tick_trampoline[
    P: Proactor
](shard_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> Int:
    return shard_opaque.unsafe_bitcast[CoreShard[P]]()[].run_one_tick()


def _shard_park_trampoline[
    P: Proactor
](
    shard_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    mut wh: WorkerHandle,
) -> Int:
    var s = shard_opaque.unsafe_bitcast[CoreShard[P]]()
    if not s[].is_doorbell_bound():
        _ = s[].doorbell()
    var dl: Optional[UInt64] = None
    if s[].wheel.active_count() > 0:
        comptime if P == SimProactor:
            s[].now_ns = (
                s[]
                .proactor_ptr()
                .unsafe_bitcast[SimProactor]()[]
                .virtual_now_ns
            )
        else:
            s[].now_ns = s[].cal_clock.now_ns()
        dl = s[].wheel.next_deadline_ns(s[].now_ns)
    var waited = s[].dekker_park_and_poll(dl, wh)
    comptime if P == SimProactor:
        if waited == 0 and dl is None:
            cpu_relax()
    return waited


def _shard_bind_doorbell_trampoline[
    P: Proactor
](shard_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    var s = shard_opaque.unsafe_bitcast[CoreShard[P]]()
    if not s[].is_doorbell_bound():
        _ = s[].doorbell()


struct ProactorIo[origin: MutOrigin, //, P: Proactor = DefaultProactor](
    Io, not Movable
):
    """Monomorphized `Io` capability backed directly by a `Proactor` (and optional `CoreShard`).

    Origin-tracked via `origin: MutOrigin` bound to the borrowed `CoreShard[P]` or
    `P` so Mojo's ASAP lifetime analysis guarantees the underlying proactor/shard
    outlives `ProactorIo` at zero runtime cost.
    """

    comptime Fd = Self.P.Fd

    var _proactor: MutPointer[Self.P, Self.origin]
    var _shard_ptr: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var _shard_slab_ptr: Optional[
        MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]
    ]
    var _shard_tick_fn: Optional[
        def(MutOpaquePointer[MutUnsafeUntrackedOrigin]) thin -> Int
    ]
    var _shard_park_fn: Optional[
        def(
            MutOpaquePointer[MutUnsafeUntrackedOrigin], mut WorkerHandle
        ) thin -> Int
    ]
    var _shard_bind_doorbell_fn: Optional[
        def(MutOpaquePointer[MutUnsafeUntrackedOrigin]) thin -> None
    ]
    var _now_ns: UInt64
    var _wh: WorkerHandle
    var _pending_tasks: IntrusiveOpQueue
    var _pin: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, Self.origin],
        worker: WorkerHandle,
    ):
        self._proactor = proactor
        self._shard_ptr = None
        self._shard_slab_ptr = None
        self._shard_tick_fn = None
        self._shard_park_fn = None
        self._shard_bind_doorbell_fn = None
        self._now_ns = 0
        self._wh = worker
        self._pending_tasks = IntrusiveOpQueue()
        self._pin = None

    def __init__(out self, ref[Self.origin] proactor: Self.P):
        self._proactor = Pointer(to=proactor)
        self._shard_ptr = None
        self._shard_slab_ptr = None
        self._shard_tick_fn = None
        self._shard_park_fn = None
        self._shard_bind_doorbell_fn = None
        self._now_ns = 0
        self._wh = WorkerHandle.standalone(
            MutPointer[UInt64, MutUnsafeUntrackedOrigin](unsafe_from_address=8),
            UInt16(0),
        )
        self._pending_tasks = IntrusiveOpQueue()
        self._pin = None

    def __init__(out self, ref[Self.origin] shard: CoreShard[Self.P]):
        self._proactor = shard.proactor_ptr().unsafe_origin_cast[Self.origin]()
        self._shard_ptr = (
            Pointer(to=shard)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        self._shard_slab_ptr = Optional(
            Pointer(to=shard.slab).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
        )
        self._shard_tick_fn = _shard_tick_trampoline[Self.P]
        self._shard_park_fn = _shard_park_trampoline[Self.P]
        self._shard_bind_doorbell_fn = _shard_bind_doorbell_trampoline[Self.P]
        self._now_ns = shard.now_ns
        self._wh = shard.worker_handle()
        self._pending_tasks = IntrusiveOpQueue()
        self._pin = None

    @inline(.always)
    def _ensure_pinned(mut self):
        if not Bool(self._pin):
            self._pin = (
                Pointer(to=self)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            if Int(self._wh.now_ns_ptr) == 8:
                self._wh.now_ns_ptr = Pointer(
                    to=self._now_ns
                ).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            if case .some(bind_fn) = self._shard_bind_doorbell_fn:
                if case .some(sp) = self._shard_ptr:
                    bind_fn(sp)

    @inline(.always)
    def proactor_ptr(
        mut self,
    ) -> MutPointer[Self.P, MutUnsafeUntrackedOrigin] __accesses(
        none Self.origin
    ):
        return self._proactor.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

    def worker[
        self_origin: MutOrigin
    ](ref[self_origin] self) -> ref[self_origin] WorkerHandle:
        return self._wh

    @inline(.always)
    def io_shard_slab_ptr(
        mut self,
    ) -> Optional[
        MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]
    ] __accesses(none Self.origin):
        return self._shard_slab_ptr

    @inline(.always)
    def supports_concurrency(self) -> Bool __accesses(none Self.origin):
        return True

    def _pump_step(
        mut self,
        allow_wait: Bool = True,
        done_node: Optional[
            MutPointer[WaitNode, MutUnsafeUntrackedOrigin]
        ] = None,
    ):
        var ran = 0
        while case .some(op) = self._pending_tasks.pop_front():
            self._wh.inline_depth = UInt8(0)
            op[].complete(self._wh, Int32(0), UInt32(0))
            ran += 1

        if case .some(tick_fn) = self._shard_tick_fn:
            if case .some(sp) = self._shard_ptr:
                ran += tick_fn(sp)
                while case .some(op) = self._pending_tasks.pop_front():
                    self._wh.inline_depth = UInt8(0)
                    op[].complete(self._wh, Int32(0), UInt32(0))
                    ran += 1
                if case .some(dn) = done_node:
                    if dn[].is_done():
                        return
                if allow_wait and ran == 0 and self._pending_tasks.is_empty():
                    if case .some(park_fn) = self._shard_park_fn:
                        _ = park_fn(sp, self._wh)
                    else:
                        _ = self._proactor[].poll_and_wait(
                            Optional[UInt64](UInt64(1_000_000)), self._wh
                        )
                return

        if allow_wait and ran == 0 and self._pending_tasks.is_empty():
            if case .some(dn) = done_node:
                if dn[].is_done():
                    return
            # Let `poll_and_wait` drain ready completions first and fuse any
            # pending SQEs + wait into a single syscall (10.4).
            _ = self._proactor[].poll_and_wait(
                Optional[UInt64](UInt64(1_000_000)), self._wh
            )
            return

        _ = self._proactor[].harvest_completions(64, self._wh)
        if self._proactor[].should_flush_sq():
            _ = self._proactor[].flush_sq()

    def _pump_until_done(
        mut self, node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin]
    ):
        var dn = Optional(node)
        while not node[].is_done():
            self._pump_step(allow_wait=True, done_node=dn)

    def async_op[S: Sender](mut self, var sender: S) raises IoError -> S.Value:
        self._ensure_pinned()
        var state = _WaitOpState[S.Value, S.Error]()
        var state_ptr = Pointer(to=state).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var op = sender^.connect(_WaitOpReceiver[S.Value, S.Error](state_ptr))
        op.start(self._wh)
        var node_ptr = Pointer(to=state.wait_node).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._pump_until_done(node_ptr)
        var res = state.take_or_raise()
        _ = op
        _ = state
        return res^

    def async_run[F: def(mut Self) -> None](mut self, var f: F):
        self._ensure_pinned()
        f(self)

    def async_run[
        F: def(mut Self) raises IoError -> None
    ](mut self, var f: F) raises IoError:
        self._ensure_pinned()
        f(self)

    def concurrent[F: def(mut Self) -> None](mut self, var f: F) raises IoError:
        self._ensure_pinned()
        f(self)

    def concurrent[
        F: def(mut Self) raises IoError -> None
    ](mut self, var f: F) raises IoError:
        self._ensure_pinned()
        f(self)

    def io_spawn_raw(
        mut self,
        entry: IoSpawnEntryFn,
        arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        done_node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
    ) raises IoError:
        self._ensure_pinned()
        var box_alloc = _alloc_group_box[_ProactorTaskNode](self)
        var tp = box_alloc[0]
        var slab_opt = box_alloc[1]
        var io_opaque = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

        def _mk() {
            imm entry, imm arg, imm io_opaque, imm done_node, imm slab_opt
        } -> _ProactorTaskNode:
            return _ProactorTaskNode(entry, arg, io_opaque, done_node, slab_opt)

        tp.unsafe_write(init_with=_mk)
        var hdr_ptr = Pointer(to=tp[].header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._pending_tasks.push_back(hdr_ptr)

    def io_await_wait_node(
        mut self, node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin]
    ) raises IoError:
        self._ensure_pinned()
        self._pump_until_done(node)

    def io_yield(mut self) raises IoError:
        self._ensure_pinned()
        self._pump_step(allow_wait=False)

    def io_accept(mut self, listen_fd: Int32) raises IoError -> Int32:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.ACCEPT, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        self._proactor[].submit_accept_multi(hdr_ptr, listen_fd, self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)
        return res

    def io_connect(
        mut self,
        fd: Int32,
        addr_ptr: ImmOpaquePointer[_],
        addr_len: UInt32,
    ) raises IoError:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.CONNECT, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var raw_addr = addr_ptr.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](raw_addr)
        self._proactor[].submit_connect(
            hdr_ptr, fd, raw_addr, addr_len, self._wh
        )
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)

    def io_recv(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
    ) raises IoError -> Int:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.RECV, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf)
        self._proactor[].submit_recv(hdr_ptr, fd, buf, length, self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)
        return Int(res)

    def io_recv_buffered(
        mut self, fd: Int32, bgid: UInt16
    ) raises IoError -> BufLease:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.RECV_BUFFERED, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        self._proactor[].submit_recv_buffered(hdr_ptr, fd, bgid, self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        var res = wn.header.res
        var flags = wn.header.flags
        _ = wn
        if res < 0:
            raise IoError(res)
        if res == 0:
            raise IoError.EOF
        return take_proactor_lease_or_raise(
            self._proactor.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            bgid,
            res,
            flags,
        )

    def io_send(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Int:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.SEND, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var raw_buf = buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](raw_buf)
        self._proactor[].submit_send(hdr_ptr, fd, raw_buf, length, self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)
        return Int(res)

    def io_writev(
        mut self,
        fd: Int32,
        iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
        iovcnt: Int,
    ) raises IoError -> Int:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.SEND, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](iov)
        self._proactor[].submit_writev(hdr_ptr, fd, iov, iovcnt, self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)
        return Int(res)

    def io_readv(
        mut self,
        fd: Int32,
        iov: MutPointer[iovec, MutUnsafeUntrackedOrigin],
        iovcnt: Int,
    ) raises IoError -> Int:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.RECV, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](iov)
        self._proactor[].submit_readv(hdr_ptr, fd, iov, iovcnt, self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)
        return Int(res)

    def io_wait_pid(mut self, pid: Int32) raises IoError:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.POLL, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        self._proactor[].submit_proc_exit(hdr_ptr, pid, self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)

    @inline(.always)
    def io_recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        self._proactor[].recycle_buf(bgid, bid, flags)

    @inline(.always)
    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        self._proactor[].recycle_buf(bgid, bid, flags)

    @inline(.always)
    def retain_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32) -> Bool:
        return self._proactor[].retain_buf(bgid, bid, flags)

    def io_file_read(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        offset: Int64,
    ) raises IoError -> Int:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.READ_AT, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf)
        self._proactor[].submit_file_read(
            hdr_ptr, fd, buf, length, offset, self._wh
        )
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)
        return Int(res)

    def io_file_write(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
        offset: Int64,
    ) raises IoError -> Int:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.WRITE_AT, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var raw_buf = buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](raw_buf)
        self._proactor[].submit_file_write(
            hdr_ptr, fd, raw_buf, length, offset, self._wh
        )
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)
        return Int(res)

    def io_fsync(mut self, fd: Int32, full_sync: Bool) raises IoError:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.FSYNC, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        self._proactor[].submit_fsync(hdr_ptr, fd, full_sync, self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)

    def io_close(mut self, fd: Int32) raises IoError:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.CLOSE, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        self._proactor[].submit_close(hdr_ptr, fd, self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)

    def io_sleep_ns(mut self, delay_ns: UInt64) raises IoError:
        self._ensure_pinned()
        comptime if Self.P == SimProactor:
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            var target = sim[].virtual_now_ns + delay_ns
            while sim[].virtual_now_ns < target:
                var rem = target - sim[].virtual_now_ns
                _ = self._proactor[].poll_and_wait(
                    Optional[UInt64](rem), self._wh
                )
        else:
            _ = self._proactor[].poll_and_wait(
                Optional[UInt64](delay_ns), self._wh
            )

    @inline(.always)
    def io_tcp_bind(
        mut self,
        addr_storage: sockaddr_storage,
        addr_len: UInt32,
        reuse_port: Bool = True,
        backlog: Int32 = 128,
    ) raises IoError -> Tuple[Int32, sockaddr_storage, UInt32]:
        comptime if Self.P == SimProactor:
            var fam = sockaddr_storage_family(addr_storage)
            var req_port: UInt16
            if fam == AF_INET:
                var sa_ptr = Pointer(to=addr_storage).unsafe_bitcast[
                    sockaddr_in
                ]()
                req_port = sockaddr_in_port(sa_ptr[])
            elif fam == AF_INET6:
                var sa6_ptr = Pointer(to=addr_storage).unsafe_bitcast[
                    sockaddr_in6
                ]()
                req_port = sockaddr_in6_port(sa6_ptr[])
            else:
                raise IoError.NOT_SUPPORTED
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            var vfd = sim[].virtual_tcp_bind(req_port, Int32(fam))
            var bound = sim[].virtual_local_addr(vfd)
            return (vfd, bound[0].copy(), bound[1])
        else:
            return _posix_tcp_bind(addr_storage, addr_len, reuse_port, backlog)

    @inline(.always)
    def io_tcp_connect(
        mut self,
        addr_storage: sockaddr_storage,
        addr_len: UInt32,
    ) raises IoError -> Int32:
        comptime if Self.P == SimProactor:
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            var vfd = sim[].virtual_tcp_connect_addr(addr_storage)
            var addr_copy = addr_storage.copy()
            var raw_addr = (
                Pointer(to=addr_copy)
                .unsafe_bitcast[NoneType]()
                .unsafe_mut_cast[False]()
                .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
            )
            self.io_connect(vfd, raw_addr, addr_len)
            _ = addr_copy
            return vfd
        else:
            comptime if (
                Self.P == KqueueProactor or Self.P == EpollProactor
            ) and (
                CompilationTarget.is_macos() or CompilationTarget.is_linux()
            ):
                # Avoid duplicate socket-setup syscalls between `_posix_tcp_connect`
                # and `ReadinessAdapter.submit_connect` by pre-registering the FdSlot.
                var domain = sockaddr_storage_family(addr_storage)
                var sock_type = SOCK_STREAM
                comptime if CompilationTarget.is_linux():
                    sock_type |= SOCK_NONBLOCK_LINUX | SOCK_CLOEXEC_LINUX
                var raw_fd = sys_socket(domain, sock_type, 0)
                if raw_fd < 0:
                    raise IoError.from_errno(errno_val())
                comptime if CompilationTarget.is_macos():
                    _ = set_nonblocking(raw_fd)
                    _ = set_nosigpipe(raw_fd, True)
                if domain != AF_UNIX:
                    _ = set_tcp_nodelay(raw_fd, True)
                comptime if Self.P == KqueueProactor:
                    var kq = self._proactor.unsafe_bitcast[KqueueProactor]()
                    kq[].adapter.fd_table.reset_fd(Int32(raw_fd))
                    _ = kq[].adapter.fd_table.ensure_slot(
                        Int32(raw_fd), is_listener=False
                    )
                else:
                    var ep = self._proactor.unsafe_bitcast[EpollProactor]()
                    ep[].adapter.fd_table.reset_fd(Int32(raw_fd))
                    if Int(raw_fd) < len(ep[]._fd_interest):
                        ep[]._fd_interest[Int(raw_fd)] = UInt32(0)
                        ep[]._kernel_interest[Int(raw_fd)] = UInt32(0)
                    _ = ep[].adapter.fd_table.ensure_slot(
                        Int32(raw_fd), is_listener=False
                    )
                var typed_fd = Int32(raw_fd)
                var sa = addr_storage.copy()
                var addr_ptr = (
                    Pointer(to=sa)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_mut_cast[False]()
                    .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
                )
                try:
                    inlined_assembly[
                        "",
                        NoneType,
                        constraints="r,~{memory}",
                        has_side_effect=True,
                    ](addr_ptr)
                    self.io_connect(typed_fd, addr_ptr, addr_len)
                    inlined_assembly[
                        "",
                        NoneType,
                        constraints="r,~{memory}",
                        has_side_effect=True,
                    ](addr_ptr)
                except err:
                    inlined_assembly[
                        "",
                        NoneType,
                        constraints="r,~{memory}",
                        has_side_effect=True,
                    ](addr_ptr)
                    _ = sa
                    try:
                        self.io_close(typed_fd)
                    except:
                        _ = close(raw_fd)
                    raise err
                _ = sa
                return typed_fd
            else:
                return _posix_tcp_connect(self, addr_storage, addr_len)

    @inline(.always)
    def io_file_open(
        mut self, path: String, flags: c_int, mode: c_int = 0o644
    ) raises IoError -> Int32:
        comptime if Self.P == SimProactor:
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            return sim[].virtual_file_open(path, flags)
        else:
            return _posix_file_open(path, flags, mode)

    def io_recv_timeout(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        timeout_ns: UInt64,
    ) raises IoError -> Int:
        self._ensure_pinned()
        return self.async_op(
            _IoRecvTimeoutSender[Self.P](
                self._proactor.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                fd,
                buf,
                length,
                timeout_ns,
            )
        )

    def io_accept_stoppable(
        mut self, listen_fd: Int32, stop_token: StopToken
    ) raises IoError -> Int32:
        self._ensure_pinned()
        return self.async_op(
            WithStopToken(
                _IoAcceptSender[Self.P](
                    self._proactor.unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ](),
                    listen_fd,
                ),
                stop_token,
            )
        )

    def io_send_timeout(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
        timeout_ns: UInt64,
    ) raises IoError -> Int:
        self._ensure_pinned()
        return self.async_op(
            _IoSendTimeoutSender[Self.P](
                self._proactor.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                fd,
                buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                length,
                timeout_ns,
            )
        )

    def io_send_stoppable(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Int:
        self._ensure_pinned()
        return self.async_op(
            WithStopToken(
                _IoSendSender[Self.P](
                    self._proactor.unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ](),
                    fd,
                    buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                    length,
                ),
                stop_token,
            )
        )

    def io_recv_stoppable(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Int:
        self._ensure_pinned()
        return self.async_op(
            WithStopToken(
                _IoRecvSender[Self.P](
                    self._proactor.unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ](),
                    fd,
                    buf,
                    length,
                ),
                stop_token,
            )
        )

    def io_wait_pid_stoppable(
        mut self, pid: Int32, stop_token: StopToken
    ) raises IoError:
        self._ensure_pinned()
        _ = self.async_op(
            WithStopToken(
                _IoProcExitSender[Self.P](
                    self._proactor.unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ](),
                    pid,
                ),
                stop_token,
            )
        )

    @inline(.always)
    def io_tcp_connect_with(
        mut self,
        addr_storage: sockaddr_storage,
        addr_len: UInt32,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int32:
        if stop_token.stop_requested():
            raise IoError.STOPPED
        comptime if Self.P == SimProactor:
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            var vfd = sim[].virtual_tcp_connect_addr(addr_storage)
            var addr_copy = addr_storage.copy()
            var raw_addr = (
                Pointer(to=addr_copy)
                .unsafe_bitcast[NoneType]()
                .unsafe_mut_cast[False]()
                .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
            )
            try:
                self.io_connect_with(
                    vfd, raw_addr, addr_len, timeout, stop_token
                )
            except err:
                _ = addr_copy
                try:
                    self.io_close(vfd)
                except:
                    pass
                raise err
            _ = addr_copy
            return vfd
        else:
            return _posix_tcp_connect_with(
                self, addr_storage, addr_len, timeout, stop_token
            )

    @inline(.always)
    def io_shard_id(self) -> Int:
        return Int(self._wh.shard_id)

    @inline(.always)
    def io_now_ns(mut self) -> UInt64:
        comptime if Self.P == SimProactor:
            return self._proactor.unsafe_bitcast[SimProactor]()[].virtual_now_ns
        else:
            comptime if (
                CompilationTarget.is_macos() or CompilationTarget.is_linux()
            ):
                return clock_gettime_nsec_np(CLOCK_MONOTONIC)
            else:
                return 0

    @inline(.always)
    def io_wall_now_ns(mut self) -> UInt64:
        return self._proactor[].proactor_wall_now_ns()

    def io_fill_random(mut self, buf: Span[mut=True, UInt8, _]) raises IoError:
        self._proactor[].fill_random(buf)

    def io_try_recv(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
    ) raises IoError -> Int:
        var rc = self._proactor[].try_recv(fd, buf, length)
        if rc < 0:
            raise IoError(rc)
        return Int(rc)

    def io_poll_readable(
        mut self,
        fd: Int32,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError:
        self._ensure_pinned()
        if stop_token.stop_requested():
            raise IoError.STOPPED
        var p = self._proactor.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        if case .some(dur) = timeout:
            var s = WithTimeout(_IoPollFdSender[Self.P](p, fd, POLLIN), dur)
            if stop_token.stop_possible():
                _ = self.async_op(WithStopToken(s^, stop_token))
            else:
                _ = self.async_op(s^)
            return
        var s = _IoPollFdSender[Self.P](p, fd, POLLIN)
        if stop_token.stop_possible():
            _ = self.async_op(WithStopToken(s^, stop_token))
        else:
            _ = self.async_op(s^)

    def io_poll_writable(
        mut self,
        fd: Int32,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError:
        self._ensure_pinned()
        if stop_token.stop_requested():
            raise IoError.STOPPED
        var p = self._proactor.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        if case .some(dur) = timeout:
            var s = WithTimeout(_IoPollFdSender[Self.P](p, fd, POLLOUT), dur)
            if stop_token.stop_possible():
                _ = self.async_op(WithStopToken(s^, stop_token))
            else:
                _ = self.async_op(s^)
            return
        var s = _IoPollFdSender[Self.P](p, fd, POLLOUT)
        if stop_token.stop_possible():
            _ = self.async_op(WithStopToken(s^, stop_token))
        else:
            _ = self.async_op(s^)

    def io_wait_readable_either(
        mut self, fd0: Int32, fd1: Int32
    ) raises IoError:
        """Races two proactor `POLLIN` waits via zero-alloc `IoSelect`."""
        self._ensure_pinned()
        var p = self._proactor.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        _ = self.async_op(
            IoSelect(
                _IoPollFdSender[Self.P](p, fd0, POLLIN),
                _IoPollFdSender[Self.P](p, fd1, POLLIN),
            )
        )

    def io_recv_with(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        self._ensure_pinned()
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if case .some(dur) = timeout:
            var p = self._proactor.unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var s = WithTimeout(_IoRecvSender[Self.P](p, fd, buf, length), dur)
            if stop_token.stop_possible():
                return self.async_op(WithStopToken(s^, stop_token))
            return self.async_op(s^)
        if stop_token.stop_possible():
            return self.io_recv_stoppable(fd, buf, length, stop_token)
        return self.io_recv(fd, buf, length)

    def io_send_with(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        self._ensure_pinned()
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if case .some(dur) = timeout:
            var p = self._proactor.unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var raw_buf = buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
            var s = WithTimeout(
                _IoSendSender[Self.P](p, fd, raw_buf, length), dur
            )
            if stop_token.stop_possible():
                return self.async_op(WithStopToken(s^, stop_token))
            return self.async_op(s^)
        if stop_token.stop_possible():
            return self.io_send_stoppable(fd, buf, length, stop_token)
        return self.io_send(fd, buf, length)

    def io_writev_with(
        mut self,
        fd: Int32,
        iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
        iovcnt: Int,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        self._ensure_pinned()
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if case .some(dur) = timeout:
            var p = self._proactor.unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var s = WithTimeout(
                _IoWritevSender[Self.P](p, fd, iov, iovcnt), dur
            )
            if stop_token.stop_possible():
                return self.async_op(WithStopToken(s^, stop_token))
            return self.async_op(s^)
        if stop_token.stop_possible():
            var p = self._proactor.unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            return self.async_op(
                WithStopToken(
                    _IoWritevSender[Self.P](p, fd, iov, iovcnt), stop_token
                )
            )
        return self.io_writev(fd, iov, iovcnt)

    def io_connect_with(
        mut self,
        fd: Int32,
        addr_ptr: ImmOpaquePointer[_],
        addr_len: UInt32,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError:
        self._ensure_pinned()
        if stop_token.stop_requested():
            raise IoError.STOPPED
        var raw_addr = addr_ptr.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        if case .some(dur) = timeout:
            var p = self._proactor.unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var s = WithTimeout(
                _IoConnectSender[Self.P](p, fd, raw_addr, addr_len), dur
            )
            if stop_token.stop_possible():
                _ = self.async_op(WithStopToken(s^, stop_token))
            else:
                _ = self.async_op(s^)
            return
        if stop_token.stop_possible():
            var p = self._proactor.unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            _ = self.async_op(
                WithStopToken(
                    _IoConnectSender[Self.P](p, fd, raw_addr, addr_len),
                    stop_token,
                )
            )
            return
        self.io_connect(fd, addr_ptr, addr_len)

    def io_sleep_with(
        mut self,
        duration: Duration,
        stop_token: StopToken = StopToken(),
    ) raises IoError:
        self._ensure_pinned()
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if stop_token.stop_possible():
            _ = self.async_op(
                WithStopToken(SleepSender(duration.as_ns()), stop_token)
            )
            return
        self.io_sleep_ns(duration.as_ns())

    def io_openat(
        mut self,
        dirfd: Int32,
        rel_path: String,
        flags: c_int,
        mode: c_int = 0o644,
    ) raises IoError -> Int32:
        self._ensure_pinned()
        var p = rel_path + "\0"
        var cstr = (
            p.as_bytes()
            .unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        var wn = WaitNode()
        wn.header.reset(OpKind.TASK, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](cstr)
        self._proactor[].submit_openat_dirfd(
            hdr_ptr, dirfd, cstr, Int32(flags), Int32(mode), self._wh
        )
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](cstr)
        var res = wn.header.res
        _ = wn
        _ = p
        if res < 0:
            raise IoError(res)
        return res

    def io_fstat(mut self, fd: Int32) raises IoError -> ProactorFileStat:
        self._ensure_pinned()
        var sbuf = ProactorStatBuf()
        var sbuf_ptr = Pointer(to=sbuf).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn = WaitNode()
        wn.header.reset(OpKind.TASK, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](sbuf_ptr)
        self._proactor[].submit_fstat(hdr_ptr, fd, sbuf_ptr, self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](sbuf_ptr)
        var res = wn.header.res
        var out = sbuf.to_file_stat()
        _ = wn
        _ = sbuf
        if res < 0:
            raise IoError(res)
        return out

    def io_canonicalize(mut self, path: String) raises IoError -> String:
        comptime if Self.P == SimProactor:
            return self._proactor.unsafe_bitcast[
                SimProactor
            ]()[].canonicalize_sim_path(path)
        else:
            var ctx = _TraitsCanonicalizeCtx(path)
            var ctx_ptr = (
                Pointer(to=ctx)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ctx_ptr)
            _ = self.io_blocking(_traits_canonicalize_cb, ctx_ptr)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ctx_ptr)
            var out = String(
                StringSpan(
                    unsafe_from_utf8=Span[UInt8, ImmUnsafeUntrackedOrigin](
                        unsafe_ptr=ctx.out_buf.unsafe_ptr()
                        .unsafe_mut_cast[False]()
                        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                        length=ctx.out_len,
                    )
                )
            )
            _ = ctx
            return out^

    def io_blocking(
        mut self,
        work_fn: BlockingWorkFn,
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ) raises IoError -> Int32:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.TASK, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        self._proactor[].submit_blocking(hdr_ptr, work_fn, ctx, self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)
        return res

    def io_openat(
        mut self, path: String, flags: c_int, mode: c_int = 0o644
    ) raises IoError -> Int32:
        self._ensure_pinned()
        var p = path + "\0"
        var cstr = (
            p.as_bytes()
            .unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        var wn = WaitNode()
        wn.header.reset(OpKind.TASK, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](cstr)
        self._proactor[].submit_openat(
            hdr_ptr, cstr, Int32(flags), Int32(mode), self._wh
        )
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](cstr)
        var res = wn.header.res
        _ = wn
        _ = p
        if res < 0:
            raise IoError(res)
        return res

    def io_statx(
        mut self, path: String, follow_symlinks: Bool = True
    ) raises IoError -> ProactorFileStat:
        self._ensure_pinned()
        var p = path + "\0"
        var cstr = (
            p.as_bytes()
            .unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        var sbuf = ProactorStatBuf()
        var sbuf_ptr = Pointer(to=sbuf).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn = WaitNode()
        wn.header.reset(OpKind.TASK, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](cstr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](sbuf_ptr)
        self._proactor[].submit_statx(
            hdr_ptr, cstr, follow_symlinks, sbuf_ptr, self._wh
        )
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](sbuf_ptr)
        var res = wn.header.res
        var out = sbuf.to_file_stat()
        _ = wn
        _ = sbuf
        _ = p
        if res < 0:
            raise IoError(res)
        return out

    def io_mkdirat(mut self, path: String, mode: c_int = 0o755) raises IoError:
        self._ensure_pinned()
        var p = path + "\0"
        var cstr = (
            p.as_bytes()
            .unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        var wn = WaitNode()
        wn.header.reset(OpKind.TASK, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](cstr)
        self._proactor[].submit_mkdirat(hdr_ptr, cstr, Int32(mode), self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](cstr)
        var res = wn.header.res
        _ = wn
        _ = p
        if res < 0:
            raise IoError(res)

    def io_unlinkat(
        mut self, path: String, is_dir: Bool = False
    ) raises IoError:
        self._ensure_pinned()
        var p = path + "\0"
        var cstr = (
            p.as_bytes()
            .unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        var wn = WaitNode()
        wn.header.reset(OpKind.TASK, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](cstr)
        self._proactor[].submit_unlinkat(hdr_ptr, cstr, is_dir, self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](cstr)
        var res = wn.header.res
        _ = wn
        _ = p
        if res < 0:
            raise IoError(res)

    def io_unlinkat(
        mut self, dirfd: Int32, rel_path: String, is_dir: Bool = False
    ) raises IoError:
        self._ensure_pinned()
        var p = rel_path + "\0"
        var cstr = (
            p.as_bytes()
            .unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        var wn = WaitNode()
        wn.header.reset(OpKind.TASK, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](cstr)
        self._proactor[].submit_unlinkat_dirfd(
            hdr_ptr, dirfd, cstr, is_dir, self._wh
        )
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](cstr)
        var res = wn.header.res
        _ = wn
        _ = p
        if res < 0:
            raise IoError(res)

    def io_renameat(mut self, src: String, dst: String) raises IoError:
        self._ensure_pinned()
        var s = src + "\0"
        var d = dst + "\0"
        var scstr = (
            s.as_bytes()
            .unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        var dcstr = (
            d.as_bytes()
            .unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        var wn = WaitNode()
        wn.header.reset(OpKind.TASK, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](scstr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](dcstr)
        self._proactor[].submit_renameat(hdr_ptr, scstr, dcstr, self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](scstr)
        var res = wn.header.res
        _ = wn
        _ = s
        _ = d
        if res < 0:
            raise IoError(res)

    def io_ftruncate(mut self, fd: Int32, size: Int64) raises IoError:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.TASK, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        self._proactor[].submit_ftruncate(hdr_ptr, fd, size, self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)

    def io_read_dir(mut self, path: String) raises IoError -> List[String]:
        comptime if Self.P == SimProactor:
            return self._proactor.unsafe_bitcast[
                SimProactor
            ]()[].virtual_read_dir(path)
        else:
            var out = List[String]()
            var ctx = _TraitsReadDirCtx(
                path,
                Pointer(to=out).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            )
            var ctx_ptr = (
                Pointer(to=ctx)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ctx_ptr)
            _ = self.io_blocking(_traits_read_dir_cb, ctx_ptr)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ctx_ptr)
            _ = ctx
            return out^

    def io_recv_buffered_timeout(
        mut self, fd: Int32, bgid: UInt16, timeout_ns: UInt64
    ) raises IoError -> BufLease:
        self._ensure_pinned()
        return self.async_op(
            _IoRecvBufferedTimeoutSender[Self.P](
                self._proactor.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                fd,
                bgid,
                timeout_ns,
            )
        )

    def io_recv_buffered_stoppable(
        mut self, fd: Int32, bgid: UInt16, stop_token: StopToken
    ) raises IoError -> BufLease:
        self._ensure_pinned()
        return self.async_op(
            WithStopToken(
                _IoRecvBufferedSender[Self.P](
                    self._proactor.unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ](),
                    fd,
                    bgid,
                ),
                stop_token,
            )
        )

    def io_recv_buffered_timeout_stoppable(
        mut self,
        fd: Int32,
        bgid: UInt16,
        timeout_ns: UInt64,
        stop_token: StopToken,
    ) raises IoError -> BufLease:
        self._ensure_pinned()
        return self.async_op(
            WithStopToken(
                _IoRecvBufferedTimeoutSender[Self.P](
                    self._proactor.unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ](),
                    fd,
                    bgid,
                    timeout_ns,
                ),
                stop_token,
            )
        )

    @inline(.always)
    def io_shutdown(mut self, fd: Int32, how: Int32) raises IoError:
        comptime if Self.P == SimProactor:
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            sim[].virtual_shutdown(fd, how)
        else:
            _posix_shutdown(fd, how)

    @inline(.always)
    def io_local_addr(
        mut self, fd: Int32
    ) raises IoError -> Tuple[sockaddr_storage, UInt32]:
        comptime if Self.P == SimProactor:
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            return sim[].virtual_local_addr(fd)
        else:
            return _posix_local_addr(fd)

    @inline(.always)
    def io_peer_addr(
        mut self, fd: Int32
    ) raises IoError -> Tuple[sockaddr_storage, UInt32]:
        comptime if Self.P == SimProactor:
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            return sim[].virtual_peer_addr(fd)
        else:
            return _posix_peer_addr(fd)

    @inline(.always)
    def io_udp_unbound(mut self) raises IoError -> Int32:
        comptime if Self.P == SimProactor:
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            return sim[].virtual_udp_unbound()
        else:
            return _posix_udp_unbound()

    @inline(.always)
    def io_udp_unbound_family(mut self, family: Int32) raises IoError -> Int32:
        comptime if Self.P == SimProactor:
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            return sim[].virtual_udp_unbound(family)
        else:
            return _posix_udp_unbound(c_int(family))

    @inline(.always)
    def io_udp_bind(
        mut self,
        addr_storage: sockaddr_storage,
        addr_len: UInt32,
        reuse_port: Bool = False,
    ) raises IoError -> Tuple[Int32, sockaddr_storage, UInt32]:
        comptime if Self.P == SimProactor:
            var fam = sockaddr_storage_family(addr_storage)
            var req_port: UInt16
            if fam == AF_INET:
                var sa_ptr = Pointer(to=addr_storage).unsafe_bitcast[
                    sockaddr_in
                ]()
                req_port = sockaddr_in_port(sa_ptr[])
            elif fam == AF_INET6:
                var sa6_ptr = Pointer(to=addr_storage).unsafe_bitcast[
                    sockaddr_in6
                ]()
                req_port = sockaddr_in6_port(sa6_ptr[])
            else:
                raise IoError.NOT_SUPPORTED
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            var vfd = sim[].virtual_udp_bind(req_port, reuse_port, Int32(fam))
            var bound = sim[].virtual_local_addr(vfd)
            return (
                vfd,
                bound[0].copy(),
                bound[1],
            )
        else:
            return _posix_udp_bind(addr_storage, addr_len, reuse_port)

    @inline(.always)
    def io_is_simulated(self) -> Bool:
        return Self.P == SimProactor

    def io_sim_dns_lookup(
        mut self, host: String
    ) raises IoError -> Tuple[List[String], UInt16]:
        comptime if Self.P == SimProactor:
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            return sim[].lookup_dns_with_port(host)
        else:
            raise IoError.NOT_SUPPORTED

    def io_recv_from(
        mut self,
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
    ) raises IoError -> Int:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.RECV_FROM, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](msg)
        self._proactor[].submit_recv_from(hdr_ptr, fd, msg, self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](msg)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)
        return Int(res)

    def io_send_to(
        mut self,
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
    ) raises IoError -> Int:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.SEND_TO, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](msg)
        self._proactor[].submit_send_to(hdr_ptr, fd, msg, self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)
        return Int(res)

    def io_recv_from_timeout(
        mut self,
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        timeout_ns: UInt64,
    ) raises IoError -> Int:
        self._ensure_pinned()
        return self.async_op(
            _IoRecvFromTimeoutSender[Self.P](
                self._proactor.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                fd,
                msg,
                timeout_ns,
            )
        )

    def io_recv_from_stoppable(
        mut self,
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        stop_token: StopToken,
    ) raises IoError -> Int:
        self._ensure_pinned()
        return self.async_op(
            WithStopToken(
                _IoRecvFromSender[Self.P](
                    self._proactor.unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ](),
                    fd,
                    msg,
                ),
                stop_token,
            )
        )

    def io_pipe_read(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
    ) raises IoError -> Int:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.RECV, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf)
        self._proactor[].submit_pipe_read(hdr_ptr, fd, buf, length, self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)
        return Int(res)

    def io_pipe_write(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Int:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.SEND, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var raw_buf = buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](raw_buf)
        self._proactor[].submit_pipe_write(
            hdr_ptr, fd, raw_buf, length, self._wh
        )
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)
        return Int(res)


# ===-----------------------------------------------------------------------===#
# IoGroup[I: Io], TaskTracker & Linear ScopedIoGroup (Zero-Leak Reaping + Fail-Fast)
# ===-----------------------------------------------------------------------===#


struct _GroupControl(Deinitable, not Movable):
    """Intrusive doubly-linked live-task tracker with O(1) completed-task reaping.
    """

    var head: Optional[MutPointer[_GroupEntryBase, MutUnsafeUntrackedOrigin]]
    var tail: Optional[MutPointer[_GroupEntryBase, MutUnsafeUntrackedOrigin]]
    var live_count: Int
    var completed_count: Int
    var max_concurrency: Int
    var first_io_err: IoError
    var first_generic_err: MaybeUninit[Error]
    var has_generic_err: Bool
    var fail_fast_stop: Optional[
        MutPointer[StopSource, MutUnsafeUntrackedOrigin]
    ]

    def __init__(out self, max_concurrency: Int = 0):
        self.head = None
        self.tail = None
        self.live_count = 0
        self.completed_count = 0
        self.max_concurrency = max_concurrency if max_concurrency > 0 else 0
        self.first_io_err = IoError.OK
        self.first_generic_err = MaybeUninit[Error]()
        self.has_generic_err = False
        self.fail_fast_stop = None

    @inline(.always)
    def push_back(
        mut self, node: MutPointer[_GroupEntryBase, MutUnsafeUntrackedOrigin]
    ):
        node[].prev = self.tail
        node[].next = None
        if case .some(t) = self.tail:
            t[].next = Optional(node)
        else:
            self.head = Optional(node)
        self.tail = Optional(node)
        self.live_count += 1

    @inline(.always)
    def unlink(
        mut self, node: MutPointer[_GroupEntryBase, MutUnsafeUntrackedOrigin]
    ):
        var prev_opt = node[].prev
        var next_opt = node[].next
        if case .some(p) = prev_opt:
            p[].next = next_opt
        else:
            self.head = next_opt
        if case .some(n) = next_opt:
            n[].prev = prev_opt
        else:
            self.tail = prev_opt
        node[].prev = None
        node[].next = None
        if self.live_count > 0:
            self.live_count -= 1

    @inline(.always)
    def harvest_error(
        mut self,
        node: MutPointer[_GroupEntryBase, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var failed = False
        if node[].has_generic_err:
            failed = True
            if not self.has_generic_err and self.first_io_err == IoError.OK:
                node[].has_generic_err = False
                self.first_generic_err.unsafe_ptr().unsafe_write(
                    node[].generic_err.unsafe_ptr().unsafe_take_pointee()
                )
                self.has_generic_err = True
        elif node[].has_err:
            failed = True
            if self.first_io_err == IoError.OK and not self.has_generic_err:
                self.first_io_err = IoError(node[].err_code)
        if failed:
            if case .some(ss_ptr) = self.fail_fast_stop:
                _ = ss_ptr[].request_stop(worker)

    @inline(.always)
    def record_io_err(mut self, err: IoError, mut worker: WorkerHandle):
        if err != IoError.OK:
            if self.first_io_err == IoError.OK and not self.has_generic_err:
                self.first_io_err = err
            if case .some(ss_ptr) = self.fail_fast_stop:
                _ = ss_ptr[].request_stop(worker)

    @inline(.always)
    def unlink_and_reap(
        mut self,
        node: MutPointer[_GroupEntryBase, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        self.unlink(node)
        self.completed_count += 1
        self.harvest_error(node, worker)

    def clear_recorded_errors(mut self):
        self.first_io_err = IoError.OK
        if self.has_generic_err:
            self.has_generic_err = False
            self.first_generic_err.unsafe_ptr().unsafe_deinit_pointee()

    def __deinit__(deinit self):
        if self.has_generic_err:
            self.first_generic_err.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.first_generic_err^)


@inline(.always)
def _clobber_ctrl(ref ctrl: _GroupControl):
    """Zero-instruction compiler barrier preventing LLVM `noalias` store-forwarding
    of `_GroupControl` fields across cooperative fiber switches where child fibers
    mutate `_GroupControl` via their saved `ctrl` pointer."""
    var p = (
        Pointer(to=ctrl)
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p)


def _group_done_resume_cb(
    node_ptr: MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
):
    var base_ptr = node_ptr.unsafe_bitcast[_GroupEntryBase]()
    if case .some(ctrl_ptr) = base_ptr[].ctrl:
        # Task completed while attached to a live IoGroup: unlink in O(1),
        # capture first error (+ trigger fail-fast StopSource if set), and
        # immediately free the task box so long-lived accept loops never leak.
        ctrl_ptr[].unlink_and_reap(base_ptr, worker)
        base_ptr[].ctrl = None
        var free_fn = base_ptr[].free_fn
        free_fn(base_ptr.unsafe_bitcast[NoneType]())
        return
    if base_ptr[].ref_state.fetch_sub[ordering=.acquire_release](
        UInt8(1)
    ) == UInt8(1):
        var free_fn = base_ptr[].free_fn
        free_fn(base_ptr.unsafe_bitcast[NoneType]())


struct _GroupEntryBase(Deinitable, not Movable):
    var wait_node: WaitNode
    var ref_state: Atomic[UInt8]
    var ctrl: Optional[MutPointer[_GroupControl, MutUnsafeUntrackedOrigin]]
    var prev: Optional[MutPointer[_GroupEntryBase, MutUnsafeUntrackedOrigin]]
    var next: Optional[MutPointer[_GroupEntryBase, MutUnsafeUntrackedOrigin]]
    var err_code: Int32
    var has_err: Bool
    var generic_err: MaybeUninit[Error]
    var has_generic_err: Bool
    var free_fn: def(MutOpaquePointer[MutUnsafeUntrackedOrigin]) thin -> None
    var slab_ptr: Optional[
        MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]
    ]

    def __init__(
        out self,
        free_fn: def(MutOpaquePointer[MutUnsafeUntrackedOrigin]) thin -> None,
    ):
        self.wait_node = WaitNode()
        self.wait_node.resume_fn = _group_done_resume_cb
        self.ref_state = Atomic[UInt8](UInt8(2))
        self.ctrl = None
        self.prev = None
        self.next = None
        self.err_code = 0
        self.has_err = False
        self.generic_err = MaybeUninit[Error]()
        self.has_generic_err = False
        self.free_fn = free_fn
        self.slab_ptr = None

    def __deinit__(deinit self):
        if self.has_generic_err:
            self.generic_err.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.generic_err^)


@inline(.always)
def _alloc_group_box[
    BoxT: AnyType, I: Io
](mut io: I) -> Tuple[
    MutPointer[BoxT, MutUnsafeUntrackedOrigin],
    Optional[MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]],
]:
    comptime cls = size_class_for_bytes(size_of[BoxT]())
    comptime if cls >= 0 and align_of[BoxT]() <= 64:
        var slab_opt = io.io_shard_slab_ptr()
        if case .some(slab) = slab_opt:
            if case .some(blk) = slab[].alloc_class(cls):
                return (blk.unsafe_bitcast[BoxT](), slab_opt)
    var ba = alloc(Layout[BoxT](length=1))
    return (
        ba^.unsafe_leak(),
        Optional[MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]](None),
    )


@inline(.always)
def _free_group_box_mem[
    BoxT: AnyType
](
    box_ptr: MutPointer[BoxT, MutUnsafeUntrackedOrigin],
    slab_opt: Optional[MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]],
):
    comptime cls = size_class_for_bytes(size_of[BoxT]())
    comptime if cls >= 0 and align_of[BoxT]() <= 64:
        if case .some(slab) = slab_opt:
            slab[].free_class(cls, box_ptr.unsafe_bitcast[NoneType]())
            return
    dealloc(
        Allocation(
            unsafe_owned_ptr=box_ptr,
            layout=Layout[BoxT](length=1),
        )
    )


struct _GroupTaskBox[I: Io, F: def(mut I) raises IoError -> None](
    Deinitable, not Movable
):
    var base: _GroupEntryBase  # Offset 0 ABI overlay!
    var func: MaybeUninit[Self.F]
    var has_func: Bool

    def __init__(out self, var f: Self.F):
        self.base = _GroupEntryBase(_free_group_box_r[Self.I, Self.F])
        self.func = MaybeUninit[Self.F](f^)
        self.has_func = True

    def __deinit__(deinit self):
        if self.has_func:
            self.func.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.func^)


def _free_group_box_r[
    I: Io, F: def(mut I) raises IoError -> None
](raw: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    var box_ptr = raw.unsafe_bitcast[_GroupTaskBox[I, F]]()
    var slab_opt = box_ptr[].base.slab_ptr
    box_ptr.unsafe_deinit_pointee()
    _free_group_box_mem(box_ptr, slab_opt)


def _group_task_entry_r[
    I: Io, F: def(mut I) raises IoError -> None
](
    io_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
):
    var box_ptr = arg.unsafe_bitcast[_GroupTaskBox[I, F]]()
    var io_ptr = io_opaque.unsafe_bitcast[I]()
    if box_ptr[].has_func:
        box_ptr[].has_func = False
        var f = box_ptr[].func.unsafe_ptr().unsafe_take_pointee()
        try:
            f(io_ptr[])
        except err:
            box_ptr[].base.has_err = True
            box_ptr[].base.err_code = err.code


struct _GroupTaskBoxInfallible[I: Io, F: def(mut I) -> None](
    Deinitable, not Movable
):
    var base: _GroupEntryBase  # Offset 0 ABI overlay!
    var func: MaybeUninit[Self.F]
    var has_func: Bool

    def __init__(out self, var f: Self.F):
        self.base = _GroupEntryBase(_free_group_box_i[Self.I, Self.F])
        self.func = MaybeUninit[Self.F](f^)
        self.has_func = True

    def __deinit__(deinit self):
        if self.has_func:
            self.func.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.func^)


def _free_group_box_i[
    I: Io, F: def(mut I) -> None
](raw: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    var box_ptr = raw.unsafe_bitcast[_GroupTaskBoxInfallible[I, F]]()
    var slab_opt = box_ptr[].base.slab_ptr
    box_ptr.unsafe_deinit_pointee()
    _free_group_box_mem(box_ptr, slab_opt)


def _group_task_entry_i[
    I: Io, F: def(mut I) -> None
](
    io_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
):
    var box_ptr = arg.unsafe_bitcast[_GroupTaskBoxInfallible[I, F]]()
    var io_ptr = io_opaque.unsafe_bitcast[I]()
    if box_ptr[].has_func:
        box_ptr[].has_func = False
        var f = box_ptr[].func.unsafe_ptr().unsafe_take_pointee()
        f(io_ptr[])


struct _GroupTaskBoxErr[I: Io, F: def(mut I) raises -> None](
    Deinitable, not Movable
):
    var base: _GroupEntryBase  # Offset 0 ABI overlay!
    var func: MaybeUninit[Self.F]
    var has_func: Bool

    def __init__(out self, var f: Self.F):
        self.base = _GroupEntryBase(_free_group_box_e[Self.I, Self.F])
        self.func = MaybeUninit[Self.F](f^)
        self.has_func = True

    def __deinit__(deinit self):
        if self.has_func:
            self.func.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.func^)


def _free_group_box_e[
    I: Io, F: def(mut I) raises -> None
](raw: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    var box_ptr = raw.unsafe_bitcast[_GroupTaskBoxErr[I, F]]()
    var slab_opt = box_ptr[].base.slab_ptr
    box_ptr.unsafe_deinit_pointee()
    _free_group_box_mem(box_ptr, slab_opt)


def _group_task_entry_e[
    I: Io, F: def(mut I) raises -> None
](
    io_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
):
    var box_ptr = arg.unsafe_bitcast[_GroupTaskBoxErr[I, F]]()
    var io_ptr = io_opaque.unsafe_bitcast[I]()
    if box_ptr[].has_func:
        box_ptr[].has_func = False
        var f = box_ptr[].func.unsafe_ptr().unsafe_take_pointee()
        try:
            f(io_ptr[])
        except err:
            box_ptr[].base.generic_err.unsafe_ptr().unsafe_write(err^)
            box_ptr[].base.has_generic_err = True


struct _GroupTaskBoxArg[
    I: Io,
    Arg: Movable & Deinitable,
    F: def(mut I, var Arg) raises IoError -> None,
](Deinitable, not Movable):
    var base: _GroupEntryBase  # Offset 0 ABI overlay!
    var func: MaybeUninit[Self.F]
    var arg: MaybeUninit[Self.Arg]
    var active: Bool

    def __init__(out self, var f: Self.F, var arg: Self.Arg):
        self.base = _GroupEntryBase(
            _free_group_box_arg_r[Self.I, Self.Arg, Self.F]
        )
        self.func = MaybeUninit[Self.F](f^)
        self.arg = MaybeUninit[Self.Arg](arg^)
        self.active = True

    def __deinit__(deinit self):
        if self.active:
            self.func.unsafe_ptr().unsafe_deinit_pointee()
            self.arg.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.func^)
        forget_deinit(self.arg^)


def _free_group_box_arg_r[
    I: Io,
    Arg: Movable & Deinitable,
    F: def(mut I, var Arg) raises IoError -> None,
](raw: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    var box_ptr = raw.unsafe_bitcast[_GroupTaskBoxArg[I, Arg, F]]()
    var slab_opt = box_ptr[].base.slab_ptr
    box_ptr.unsafe_deinit_pointee()
    _free_group_box_mem(box_ptr, slab_opt)


def _group_task_entry_arg_r[
    I: Io,
    Arg: Movable & Deinitable,
    F: def(mut I, var Arg) raises IoError -> None,
](
    io_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
):
    var box_ptr = arg.unsafe_bitcast[_GroupTaskBoxArg[I, Arg, F]]()
    var io_ptr = io_opaque.unsafe_bitcast[I]()
    if box_ptr[].active:
        box_ptr[].active = False
        var f = box_ptr[].func.unsafe_ptr().unsafe_take_pointee()
        var a = box_ptr[].arg.unsafe_ptr().unsafe_take_pointee()
        try:
            f(io_ptr[], a^)
        except err:
            box_ptr[].base.has_err = True
            box_ptr[].base.err_code = err.code


struct _GroupTaskBoxArgInfallible[
    I: Io,
    Arg: Movable & Deinitable,
    F: def(mut I, var Arg) -> None,
](Deinitable, not Movable):
    var base: _GroupEntryBase  # Offset 0 ABI overlay!
    var func: MaybeUninit[Self.F]
    var arg: MaybeUninit[Self.Arg]
    var active: Bool

    def __init__(out self, var f: Self.F, var arg: Self.Arg):
        self.base = _GroupEntryBase(
            _free_group_box_arg_i[Self.I, Self.Arg, Self.F]
        )
        self.func = MaybeUninit[Self.F](f^)
        self.arg = MaybeUninit[Self.Arg](arg^)
        self.active = True

    def __deinit__(deinit self):
        if self.active:
            self.func.unsafe_ptr().unsafe_deinit_pointee()
            self.arg.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.func^)
        forget_deinit(self.arg^)


def _free_group_box_arg_i[
    I: Io,
    Arg: Movable & Deinitable,
    F: def(mut I, var Arg) -> None,
](raw: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    var box_ptr = raw.unsafe_bitcast[_GroupTaskBoxArgInfallible[I, Arg, F]]()
    var slab_opt = box_ptr[].base.slab_ptr
    box_ptr.unsafe_deinit_pointee()
    _free_group_box_mem(box_ptr, slab_opt)


def _group_task_entry_arg_i[
    I: Io,
    Arg: Movable & Deinitable,
    F: def(mut I, var Arg) -> None,
](
    io_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
):
    var box_ptr = arg.unsafe_bitcast[_GroupTaskBoxArgInfallible[I, Arg, F]]()
    var io_ptr = io_opaque.unsafe_bitcast[I]()
    if box_ptr[].active:
        box_ptr[].active = False
        var f = box_ptr[].func.unsafe_ptr().unsafe_take_pointee()
        var a = box_ptr[].arg.unsafe_ptr().unsafe_take_pointee()
        f(io_ptr[], a^)


struct _GroupTaskBoxArgErr[
    I: Io,
    Arg: Movable & Deinitable,
    F: def(mut I, var Arg) raises -> None,
](Deinitable, not Movable):
    var base: _GroupEntryBase  # Offset 0 ABI overlay!
    var func: MaybeUninit[Self.F]
    var arg: MaybeUninit[Self.Arg]
    var active: Bool

    def __init__(out self, var f: Self.F, var arg: Self.Arg):
        self.base = _GroupEntryBase(
            _free_group_box_arg_e[Self.I, Self.Arg, Self.F]
        )
        self.func = MaybeUninit[Self.F](f^)
        self.arg = MaybeUninit[Self.Arg](arg^)
        self.active = True

    def __deinit__(deinit self):
        if self.active:
            self.func.unsafe_ptr().unsafe_deinit_pointee()
            self.arg.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.func^)
        forget_deinit(self.arg^)


def _free_group_box_arg_e[
    I: Io,
    Arg: Movable & Deinitable,
    F: def(mut I, var Arg) raises -> None,
](raw: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    var box_ptr = raw.unsafe_bitcast[_GroupTaskBoxArgErr[I, Arg, F]]()
    var slab_opt = box_ptr[].base.slab_ptr
    box_ptr.unsafe_deinit_pointee()
    _free_group_box_mem(box_ptr, slab_opt)


def _group_task_entry_arg_e[
    I: Io,
    Arg: Movable & Deinitable,
    F: def(mut I, var Arg) raises -> None,
](
    io_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
):
    var box_ptr = arg.unsafe_bitcast[_GroupTaskBoxArgErr[I, Arg, F]]()
    var io_ptr = io_opaque.unsafe_bitcast[I]()
    if box_ptr[].active:
        box_ptr[].active = False
        var f = box_ptr[].func.unsafe_ptr().unsafe_take_pointee()
        var a = box_ptr[].arg.unsafe_ptr().unsafe_take_pointee()
        try:
            f(io_ptr[], a^)
        except err:
            box_ptr[].base.generic_err.unsafe_ptr().unsafe_write(err^)
            box_ptr[].base.has_generic_err = True


struct IoGroup[I: Io = EagerIo](Deinitable, not Movable):
    """Structured concurrency task group monomorphized over `I: Io`.

    Tracks live tasks in an intrusive O(1) doubly-linked list and **reaps
    completed task boxes immediately on exit** so long-lived accept loops
    retain O(concurrent live tasks) memory with zero unbounded growth.

    Supports optional `max_concurrency` caps, fail-fast cancellation via
    `set_fail_fast(stop_source)`, and per-task stack sizing via
    `usable_stack_bytes` (defaulting to 64 KiB with zero overhead).
    """

    var _ctrl: _GroupControl

    def __init__(out self, max_concurrency: Int = 0):
        self._ctrl = _GroupControl(max_concurrency)

    @staticmethod
    @inline(.always)
    def for_io[
        T: Io
    ](mut io: T, max_concurrency: Int = 0, out group: IoGroup[T]):
        """Creates an `IoGroup[T]` inferring `T` directly from `io`."""
        group = IoGroup[T](max_concurrency)

    @staticmethod
    @inline(.always)
    def with_max_concurrency[
        T: Io
    ](mut io: T, max_concurrency: Int, out group: IoGroup[T]):
        """Creates an `IoGroup[T]` enforcing a concurrency cap of `max_concurrency`.
        """
        group = IoGroup[T](max_concurrency)

    @staticmethod
    @inline(.always)
    def with_fail_fast[
        T: Io
    ](
        mut io: T,
        mut stop_source: StopSource,
        max_concurrency: Int = 0,
        out group: IoGroup[T],
    ):
        """Creates an `IoGroup[T]` that triggers `stop_source.request_stop(...)` on first child error.
        """
        group = IoGroup[T](max_concurrency)
        group.set_fail_fast(stop_source)

    @inline(.always)
    def set_max_concurrency(mut self, limit: Int):
        """Sets the maximum number of concurrently live tasks (`0` = unbounded).
        """
        self._ctrl.max_concurrency = limit if limit > 0 else 0

    @inline(.always)
    def set_fail_fast(mut self, mut stop_source: StopSource):
        """Binds `stop_source` so the first failing child task triggers cooperative cancellation.
        """
        self._ctrl.fail_fast_stop = Optional(
            Pointer(to=stop_source).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
        )

    @inline(.always)
    def clear_fail_fast(mut self):
        self._ctrl.fail_fast_stop = None

    @inline(.always)
    def live_count(self) -> Int:
        """Number of currently live (not yet completed & reaped) tasks."""
        _clobber_ctrl(self._ctrl)
        return self._ctrl.live_count

    @inline(.always)
    def completed_count(self) -> Int:
        """Total number of completed and reaped tasks in this group."""
        _clobber_ctrl(self._ctrl)
        return self._ctrl.completed_count

    def reap_completed(mut self, mut worker: WorkerHandle) -> Int:
        """Explicitly reaps any tasks already marked `is_done()` in the live list.
        """
        _clobber_ctrl(self._ctrl)
        var reaped = 0
        var cur = self._ctrl.head
        while case .some(base_ptr) = cur:
            var next_opt = base_ptr[].next
            if base_ptr[].wait_node.is_done():
                self._ctrl.unlink_and_reap(base_ptr, worker)
                base_ptr[].ctrl = None
                base_ptr[].wait_node.fiber_ctx = None
                var free_fn = base_ptr[].free_fn
                free_fn(base_ptr.unsafe_bitcast[NoneType]())
                reaped += 1
            cur = next_opt
        _clobber_ctrl(self._ctrl)
        return reaped

    def _await_and_reap_one(
        mut self,
        mut io: Self.I,
        base_ptr: MutPointer[_GroupEntryBase, MutUnsafeUntrackedOrigin],
    ) -> IoError:
        """Unlinks `base_ptr`, awaits its `WaitNode`, and frees safely without UAF.
        """
        self._ctrl.unlink(base_ptr)
        base_ptr[].ctrl = None
        _clobber_ctrl(self._ctrl)
        var wn_ptr = Pointer(to=base_ptr[].wait_node).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var await_err = IoError.OK
        try:
            io.io_await_wait_node(wn_ptr)
        except err:
            await_err = err
        _clobber_ctrl(self._ctrl)

        if wn_ptr[].is_done():
            self._ctrl.completed_count += 1
            self._ctrl.harvest_error(base_ptr, io.worker())
            if await_err != IoError.OK:
                self._ctrl.record_io_err(await_err, io.worker())
            wn_ptr[].fiber_ctx = None
            var free_fn = base_ptr[].free_fn
            free_fn(base_ptr.unsafe_bitcast[NoneType]())
        else:
            # Child is still running (e.g. `io_await_wait_node` raised early):
            # restore `_group_done_resume_cb` & drop our ref instead of freeing
            # so the running child safely frees its own box on exit (zero UAF).
            if await_err != IoError.OK:
                self._ctrl.record_io_err(await_err, io.worker())
            wn_ptr[].fiber_ctx = None
            wn_ptr[].resume_fn = _group_done_resume_cb
            if base_ptr[].ref_state.fetch_sub[ordering=.acquire_release](
                UInt8(1)
            ) == UInt8(1):
                var free_fn = base_ptr[].free_fn
                free_fn(base_ptr.unsafe_bitcast[NoneType]())
        _clobber_ctrl(self._ctrl)
        return await_err

    def wait_one(mut self, mut io: Self.I) raises IoError -> Bool:
        """Awaits at least one live task to complete and reap; returns `False` if empty.
        """
        _clobber_ctrl(self._ctrl)
        guard case .some(var base_ptr) = self._ctrl.head else:
            return False
        var err = self._await_and_reap_one(io, base_ptr)
        if err != IoError.OK:
            raise err
        return True

    @inline(.always)
    def _enforce_concurrency_cap(mut self, mut io: Self.I) raises IoError:
        _clobber_ctrl(self._ctrl)
        if (
            self._ctrl.max_concurrency > 0
            and self._ctrl.live_count >= self._ctrl.max_concurrency
        ):
            _clobber_ctrl(self._ctrl)
            io.io_yield()
            _clobber_ctrl(self._ctrl)
            while self._ctrl.live_count >= self._ctrl.max_concurrency:
                if not self.wait_one(io):
                    break
                _clobber_ctrl(self._ctrl)

    @inline(.always)
    def _launch_box(
        mut self,
        mut io: Self.I,
        entry: IoSpawnEntryFn,
        base_ptr: MutPointer[_GroupEntryBase, MutUnsafeUntrackedOrigin],
        usable_stack_bytes: Int,
    ) raises IoError:
        _clobber_ctrl(self._ctrl)
        var ctrl_ptr = Pointer(to=self._ctrl).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        base_ptr[].ctrl = Optional(ctrl_ptr)
        self._ctrl.push_back(base_ptr)
        _clobber_ctrl(self._ctrl)
        var wn_ptr = Pointer(to=base_ptr[].wait_node).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        try:
            if usable_stack_bytes == DEFAULT_SPAWN_STACK_BYTES:
                io.io_spawn_raw(
                    entry,
                    base_ptr.unsafe_bitcast[NoneType](),
                    wn_ptr,
                )
            else:
                io.io_spawn_raw_with_stack(
                    entry,
                    base_ptr.unsafe_bitcast[NoneType](),
                    wn_ptr,
                    usable_stack_bytes,
                )
        except err:
            _clobber_ctrl(self._ctrl)
            self._ctrl.unlink(base_ptr)
            base_ptr[].ctrl = None
            var free_fn = base_ptr[].free_fn
            free_fn(base_ptr.unsafe_bitcast[NoneType]())
            raise err
        _clobber_ctrl(self._ctrl)

    def spawn[
        Arg: Movable & Deinitable,
        F: def(mut Self.I, var Arg) raises IoError -> None,
    ](
        mut self,
        mut io: Self.I,
        var arg: Arg,
        var f: F,
        usable_stack_bytes: Int = DEFAULT_SPAWN_STACK_BYTES,
    ) raises IoError:
        """Spawns a `raises IoError` task taking ownership of `arg` inline in the task box.
        """
        self._enforce_concurrency_cap(io)
        var box_alloc = _alloc_group_box[_GroupTaskBoxArg[Self.I, Arg, F]](io)
        var bp = box_alloc[0]
        var f_holder = MaybeUninit[F](f^)
        var a_holder = MaybeUninit[Arg](arg^)
        var fp = f_holder.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var ap = a_holder.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        def _mk() {imm fp, imm ap} -> _GroupTaskBoxArg[Self.I, Arg, F]:
            return _GroupTaskBoxArg[Self.I, Arg, F](
                fp.unsafe_take_pointee(), ap.unsafe_take_pointee()
            )

        bp.unsafe_write(init_with=_mk)
        forget_deinit(f_holder^)
        forget_deinit(a_holder^)
        bp[].base.slab_ptr = box_alloc[1]
        self._launch_box(
            io,
            _group_task_entry_arg_r[Self.I, Arg, F],
            bp.unsafe_bitcast[_GroupEntryBase](),
            usable_stack_bytes,
        )

    def spawn[
        Arg: Movable & Deinitable,
        F: def(mut Self.I, var Arg) raises -> None,
    ](
        mut self,
        mut io: Self.I,
        var arg: Arg,
        var f: F,
        usable_stack_bytes: Int = DEFAULT_SPAWN_STACK_BYTES,
    ) raises IoError:
        """Spawns a standard `raises` (`Error`) task taking ownership of `arg` inline in the task box.
        """
        self._enforce_concurrency_cap(io)
        var box_alloc = _alloc_group_box[_GroupTaskBoxArgErr[Self.I, Arg, F]](
            io
        )
        var bp = box_alloc[0]
        var f_holder = MaybeUninit[F](f^)
        var a_holder = MaybeUninit[Arg](arg^)
        var fp = f_holder.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var ap = a_holder.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        def _mk() {imm fp, imm ap} -> _GroupTaskBoxArgErr[Self.I, Arg, F]:
            return _GroupTaskBoxArgErr[Self.I, Arg, F](
                fp.unsafe_take_pointee(), ap.unsafe_take_pointee()
            )

        bp.unsafe_write(init_with=_mk)
        forget_deinit(f_holder^)
        forget_deinit(a_holder^)
        bp[].base.slab_ptr = box_alloc[1]
        self._launch_box(
            io,
            _group_task_entry_arg_e[Self.I, Arg, F],
            bp.unsafe_bitcast[_GroupEntryBase](),
            usable_stack_bytes,
        )

    def spawn[
        Arg: Movable & Deinitable,
        F: def(mut Self.I, var Arg) -> None,
    ](
        mut self,
        mut io: Self.I,
        var arg: Arg,
        var f: F,
        usable_stack_bytes: Int = DEFAULT_SPAWN_STACK_BYTES,
    ) raises IoError:
        """Spawns an infallible task taking ownership of `arg` inline in the task box.
        """
        self._enforce_concurrency_cap(io)
        var box_alloc = _alloc_group_box[
            _GroupTaskBoxArgInfallible[Self.I, Arg, F]
        ](io)
        var bp = box_alloc[0]
        var f_holder = MaybeUninit[F](f^)
        var a_holder = MaybeUninit[Arg](arg^)
        var fp = f_holder.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var ap = a_holder.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        def _mk() {
            imm fp, imm ap
        } -> _GroupTaskBoxArgInfallible[Self.I, Arg, F]:
            return _GroupTaskBoxArgInfallible[Self.I, Arg, F](
                fp.unsafe_take_pointee(), ap.unsafe_take_pointee()
            )

        bp.unsafe_write(init_with=_mk)
        forget_deinit(f_holder^)
        forget_deinit(a_holder^)
        bp[].base.slab_ptr = box_alloc[1]
        self._launch_box(
            io,
            _group_task_entry_arg_i[Self.I, Arg, F],
            bp.unsafe_bitcast[_GroupEntryBase](),
            usable_stack_bytes,
        )

    def spawn[
        F: def(mut Self.I) raises IoError -> None
    ](
        mut self,
        mut io: Self.I,
        var f: F,
        usable_stack_bytes: Int = DEFAULT_SPAWN_STACK_BYTES,
    ) raises IoError:
        """Spawns a `raises IoError` task on `io`. Use `{var x}` captures in loops.
        """
        self._enforce_concurrency_cap(io)
        var box_alloc = _alloc_group_box[_GroupTaskBox[Self.I, F]](io)
        var bp = box_alloc[0]
        var f_holder = MaybeUninit[F](f^)
        var fp = f_holder.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        def _mk() {imm fp} -> _GroupTaskBox[Self.I, F]:
            return _GroupTaskBox[Self.I, F](fp.unsafe_take_pointee())

        bp.unsafe_write(init_with=_mk)
        forget_deinit(f_holder^)
        bp[].base.slab_ptr = box_alloc[1]
        self._launch_box(
            io,
            _group_task_entry_r[Self.I, F],
            bp.unsafe_bitcast[_GroupEntryBase](),
            usable_stack_bytes,
        )

    def spawn[
        F: def(mut Self.I) raises -> None
    ](
        mut self,
        mut io: Self.I,
        var f: F,
        usable_stack_bytes: Int = DEFAULT_SPAWN_STACK_BYTES,
    ) raises IoError:
        """Spawns a standard `raises` (`Error`) task on `io`. Use `{var x}` captures in loops.
        """
        self._enforce_concurrency_cap(io)
        var box_alloc = _alloc_group_box[_GroupTaskBoxErr[Self.I, F]](io)
        var bp = box_alloc[0]
        var f_holder = MaybeUninit[F](f^)
        var fp = f_holder.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        def _mk() {imm fp} -> _GroupTaskBoxErr[Self.I, F]:
            return _GroupTaskBoxErr[Self.I, F](fp.unsafe_take_pointee())

        bp.unsafe_write(init_with=_mk)
        forget_deinit(f_holder^)
        bp[].base.slab_ptr = box_alloc[1]
        self._launch_box(
            io,
            _group_task_entry_e[Self.I, F],
            bp.unsafe_bitcast[_GroupEntryBase](),
            usable_stack_bytes,
        )

    def spawn[
        F: def(mut Self.I) -> None
    ](
        mut self,
        mut io: Self.I,
        var f: F,
        usable_stack_bytes: Int = DEFAULT_SPAWN_STACK_BYTES,
    ) raises IoError:
        """Spawns an infallible task on `io`. Use `{var x}` captures in loops.
        """
        self._enforce_concurrency_cap(io)
        var box_alloc = _alloc_group_box[_GroupTaskBoxInfallible[Self.I, F]](io)
        var bp = box_alloc[0]
        var f_holder = MaybeUninit[F](f^)
        var fp = f_holder.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        def _mk() {imm fp} -> _GroupTaskBoxInfallible[Self.I, F]:
            return _GroupTaskBoxInfallible[Self.I, F](fp.unsafe_take_pointee())

        bp.unsafe_write(init_with=_mk)
        forget_deinit(f_holder^)
        bp[].base.slab_ptr = box_alloc[1]
        self._launch_box(
            io,
            _group_task_entry_i[Self.I, F],
            bp.unsafe_bitcast[_GroupEntryBase](),
            usable_stack_bytes,
        )

    def spawn_fail_fast[
        F: def(mut Self.I) raises IoError -> None
    ](
        mut self,
        mut io: Self.I,
        mut stop_source: StopSource,
        var f: F,
        usable_stack_bytes: Int = DEFAULT_SPAWN_STACK_BYTES,
    ) raises IoError:
        """Binds `stop_source` for fail-fast cancellation and spawns `f`."""
        self.set_fail_fast(stop_source)
        self.spawn(io, f^, usable_stack_bytes)

    def spawn_fail_fast[
        Arg: Movable & Deinitable,
        F: def(mut Self.I, var Arg) raises IoError -> None,
    ](
        mut self,
        mut io: Self.I,
        mut stop_source: StopSource,
        var arg: Arg,
        var f: F,
        usable_stack_bytes: Int = DEFAULT_SPAWN_STACK_BYTES,
    ) raises IoError:
        """Binds `stop_source` for fail-fast cancellation and spawns `(arg, f)`.
        """
        self.set_fail_fast(stop_source)
        self.spawn(io, arg^, f^, usable_stack_bytes)

    def _drain_all_live(mut self, mut io: Self.I):
        _clobber_ctrl(self._ctrl)
        while case .some(var base_ptr) = self._ctrl.head:
            _ = self._await_and_reap_one(io, base_ptr)
            _clobber_ctrl(self._ctrl)

    def join_all(mut self, mut io: Self.I) raises IoError:
        """Awaits all currently live tasks without consuming `self` and raises the first `IoError`.
        """
        self._drain_all_live(io)
        _clobber_ctrl(self._ctrl)
        var io_err = self._ctrl.first_io_err
        var has_gen = self._ctrl.has_generic_err
        self._ctrl.clear_recorded_errors()
        if io_err != IoError.OK:
            raise io_err
        if has_gen:
            raise IoError.IO

    def join_all_raising(mut self, mut io: Self.I) raises:
        """Awaits all currently live tasks without consuming `self` and raises the first `Error` or `IoError`.
        """
        self._drain_all_live(io)
        _clobber_ctrl(self._ctrl)
        if self._ctrl.has_generic_err:
            self._ctrl.has_generic_err = False
            var gerr = (
                self._ctrl.first_generic_err.unsafe_ptr().unsafe_take_pointee()
            )
            self._ctrl.first_io_err = IoError.OK
            raise gerr^
        var io_err = self._ctrl.first_io_err
        self._ctrl.first_io_err = IoError.OK
        if io_err != IoError.OK:
            raise Error(String(io_err))

    def wait_all(deinit self, mut io: Self.I) raises IoError:
        """Consumes this `IoGroup`, joins all live tasks safely, and raises the first `IoError`.
        """
        self.join_all(io)

    def close_and_wait(deinit self, mut io: Self.I) raises IoError:
        """Alias for `wait_all` matching `TaskTracker.close_and_wait(io)`."""
        self.join_all(io)

    def wait_all_raising(deinit self, mut io: Self.I) raises:
        """Consumes this `IoGroup`, joins all live tasks safely, and raises the first `Error` or `IoError`.
        """
        self.join_all_raising(io)

    def __deinit__(deinit self):
        _clobber_ctrl(self._ctrl)
        self._ctrl.fail_fast_stop = None
        while case .some(var base_ptr) = self._ctrl.head:
            self._ctrl.unlink(base_ptr)
            base_ptr[].ctrl = None
            base_ptr[].wait_node.fiber_ctx = None
            base_ptr[].wait_node.resume_fn = _group_done_resume_cb
            if base_ptr[].wait_node.is_done() or base_ptr[].ref_state.fetch_sub[
                ordering=.acquire_release
            ](UInt8(1)) == UInt8(1):
                var free_fn = base_ptr[].free_fn
                free_fn(base_ptr.unsafe_bitcast[NoneType]())


comptime TaskTracker = IoGroup


struct _ScopedIoGroupHandle[I: Io](Deinitable, not Movable):
    """Interior handle returned by `with io.scope() as grp:` (free of `io_origin`).
    """

    var _group: IoGroup[Self.I]
    var _stop_src: StopSource
    var _fail_fast: Bool

    @inline(.always)
    def __init__(
        out self,
        max_concurrency: Int = 0,
        fail_fast: Bool = True,
    ):
        self._group = IoGroup[Self.I](max_concurrency)
        self._stop_src = StopSource()
        self._fail_fast = fail_fast

    @inline(.always)
    def stop_token(mut self) -> StopToken:
        """Returns a cooperative `StopToken` cancelled on scope error unwind or fail-fast error.
        """
        return self._stop_src.token()

    @inline(.always)
    def request_stop(mut self, mut io: Self.I):
        """Requests cooperative cancellation for all tasks observing `stop_token()`.
        """
        _ = self._stop_src.request_stop(io.worker())

    @inline(.always)
    def live_count(self) -> Int:
        return self._group.live_count()

    @inline(.always)
    def completed_count(self) -> Int:
        return self._group.completed_count()

    @inline(.always)
    def set_max_concurrency(mut self, limit: Int):
        self._group.set_max_concurrency(limit)

    @inline(.always)
    def wait_one(mut self, mut io: Self.I) raises IoError -> Bool:
        return self._group.wait_one(io)

    @inline(.always)
    def join_all(mut self, mut io: Self.I) raises IoError:
        self._group.join_all(io)

    @inline(.always)
    def join_all_raising(mut self, mut io: Self.I) raises:
        self._group.join_all_raising(io)

    @inline(.always)
    def spawn[
        Arg: Movable & Deinitable,
        F: def(mut Self.I, var Arg) raises IoError -> None,
    ](
        mut self,
        mut io: Self.I,
        var arg: Arg,
        var f: F,
        usable_stack_bytes: Int = DEFAULT_SPAWN_STACK_BYTES,
    ) raises IoError:
        self._group.spawn(io, arg^, f^, usable_stack_bytes)

    @inline(.always)
    def spawn[
        Arg: Movable & Deinitable,
        F: def(mut Self.I, var Arg) raises -> None,
    ](
        mut self,
        mut io: Self.I,
        var arg: Arg,
        var f: F,
        usable_stack_bytes: Int = DEFAULT_SPAWN_STACK_BYTES,
    ) raises IoError:
        self._group.spawn(io, arg^, f^, usable_stack_bytes)

    @inline(.always)
    def spawn[
        Arg: Movable & Deinitable,
        F: def(mut Self.I, var Arg) -> None,
    ](
        mut self,
        mut io: Self.I,
        var arg: Arg,
        var f: F,
        usable_stack_bytes: Int = DEFAULT_SPAWN_STACK_BYTES,
    ) raises IoError:
        self._group.spawn(io, arg^, f^, usable_stack_bytes)

    @inline(.always)
    def spawn[
        F: def(mut Self.I) raises IoError -> None
    ](
        mut self,
        mut io: Self.I,
        var f: F,
        usable_stack_bytes: Int = DEFAULT_SPAWN_STACK_BYTES,
    ) raises IoError:
        self._group.spawn(io, f^, usable_stack_bytes)

    @inline(.always)
    def spawn[
        F: def(mut Self.I) raises -> None
    ](
        mut self,
        mut io: Self.I,
        var f: F,
        usable_stack_bytes: Int = DEFAULT_SPAWN_STACK_BYTES,
    ) raises IoError:
        self._group.spawn(io, f^, usable_stack_bytes)

    @inline(.always)
    def spawn[
        F: def(mut Self.I) -> None
    ](
        mut self,
        mut io: Self.I,
        var f: F,
        usable_stack_bytes: Int = DEFAULT_SPAWN_STACK_BYTES,
    ) raises IoError:
        self._group.spawn(io, f^, usable_stack_bytes)


struct ScopedIoGroup[
    io_origin: MutOrigin,
    //,
    I: Io,
](
    not Deinitable else (
        "ScopedIoGroup must be consumed via `with io.scope() as grp:` so"
        " child tasks are always joined before enclosing stack captures unwind"
    ),
    not Movable,
):
    """Linear (`not Deinitable`) structured-concurrency nursery returned by `io.scope()`.

    Guarantees on BOTH normal exit and `raise` unwind that:
      1. On error unwind, the nursery's child `StopSource` fires immediately.
      2. All spawned child tasks are unconditionally joined BEFORE `__exit__`
         returns, preventing parent-unwind detachment UAF on stack captures.
    """

    var _inner: _ScopedIoGroupHandle[Self.I]
    var _io: MutPointer[Self.I, Self.io_origin]

    @inline(.always)
    def __init__(
        out self,
        ref[Self.io_origin] io: Self.I,
        max_concurrency: Int = 0,
        fail_fast: Bool = True,
    ):
        self._inner = _ScopedIoGroupHandle[Self.I](max_concurrency, fail_fast)
        self._io = Pointer(to=io)

    @inline(.always)
    def __enter__(
        mut self,
    ) -> MutPointer[
        _ScopedIoGroupHandle[Self.I], origin_of(self._inner)
    ] __accesses(none Self.io_origin):
        if self._inner._fail_fast:
            self._inner._group.set_fail_fast(self._inner._stop_src)
        return Pointer(to=self._inner)

    def __exit__(deinit self):
        self._inner._group._drain_all_live(self._io[])
        self._inner._group.clear_fail_fast()

    def __exit__[E: AnyType](deinit self, error: E) -> Bool:
        _ = self._inner._stop_src.request_stop(self._io[].worker())
        self._inner._group._drain_all_live(self._io[])
        self._inner._group.clear_fail_fast()
        return False


# ===-----------------------------------------------------------------------===#
# IoSelect Re-Export & `io_select` Helper
# ===-----------------------------------------------------------------------===#


comptime IoSelect = CoreIoSelect


def io_select[
    I: Io, S1: Sender, S2: Sender
](mut io: I, var s1: S1, var s2: S2) raises IoError -> SelectValue[
    downcast[S1.Value, Deinitable], downcast[S2.Value, Deinitable]
] where conforms_to(S1.Value, Deinitable) and conforms_to(S2.Value, Deinitable):
    """Races two senders on `io: I`, suspending or pumping until winner completes & loser drains.
    """
    return io.async_op(CoreIoSelect[S1, S2](s1^, s2^))


# ===-----------------------------------------------------------------------===#
# Absolute `Deadline` & Intrusive O(1) `IdleTracker` (`13.7`)
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct Deadline(
    Comparable, Defaultable, Equatable, TrivialRegisterPassable, Writable
):
    """Zero-cost 8-byte absolute monotonic/virtual deadline (`13.7`).

    Unlike per-call relative timeouts (`recv_timeout`), a single `Deadline`
    bounds an entire multi-read or multi-write exchange against Slowloris
    attacks (e.g. `stream.recv_until(io, buf, dl)` / `send_all_until`).
    """

    var at_ns: UInt64

    comptime NEVER = Self(UInt64.max)

    @inline(.always)
    def __init__(out self):
        self.at_ns = UInt64.max

    @staticmethod
    @inline(.always)
    def never() -> Self:
        return Self(UInt64.max)

    @staticmethod
    @inline(.always)
    def at(timestamp_ns: UInt64) -> Self:
        return Self(timestamp_ns)

    @staticmethod
    @inline(.always)
    def after_ns(now_ns: UInt64, delta_ns: UInt64) -> Self:
        if UInt64.max - now_ns <= delta_ns:
            return Self(UInt64.max)
        return Self(now_ns + delta_ns)

    @staticmethod
    @inline(.always)
    def after[I: Io](mut io: I, duration: Duration) -> Self:
        """Computes a deadline `duration` from `io`'s monotonic or virtual clock.
        """
        return Self.after_ns(io.worker().now_ns(), duration.as_ns())

    @staticmethod
    @inline(.always)
    def after(mut worker: WorkerHandle, duration: Duration) -> Self:
        return Self.after_ns(worker.now_ns(), duration.as_ns())

    @inline(.always)
    def is_never(self) -> Bool:
        return self.at_ns == UInt64.max

    @inline(.always)
    def is_expired(self, now_ns: UInt64) -> Bool:
        return not self.is_never() and now_ns >= self.at_ns

    @inline(.always)
    def is_expired[I: Io](self, mut io: I) -> Bool:
        return self.is_expired(io.worker().now_ns())

    @inline(.always)
    def remaining_ns(self, now_ns: UInt64) -> UInt64:
        if self.is_never():
            return UInt64.max
        if now_ns >= self.at_ns:
            return UInt64(0)
        return self.at_ns - now_ns

    @inline(.always)
    def remaining_ns[I: Io](self, mut io: I) -> UInt64:
        return self.remaining_ns(io.worker().now_ns())

    @inline(.always)
    def remaining(self, now_ns: UInt64) -> Duration:
        return Duration(self.remaining_ns(now_ns))

    @inline(.always)
    def remaining[I: Io](self, mut io: I) -> Duration:
        return Duration(self.remaining_ns(io.worker().now_ns()))

    @inline(.always)
    def __eq__(self, other: Self) -> Bool:
        return self.at_ns == other.at_ns

    @inline(.always)
    def __lt__(self, other: Self) -> Bool:
        return self.at_ns < other.at_ns

    def write_to[W: Writer](self, mut writer: W):
        if self.is_never():
            writer.write("Deadline(never)")
        else:
            writer.write("Deadline(", self.at_ns, "ns)")


comptime IdleEvictFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], mut WorkerHandle
) thin -> None


@inline(.always)
def _clobber_idle_tracker(ref tracker: IdleTracker):
    """Zero-instruction barrier preventing LLVM `noalias` forwarding across yields.
    """
    var p = (
        Pointer(to=tracker)
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p)


struct IdleEntry(Deinitable, not Movable):
    """Stack-pinned intrusive LRU node tracked by `IdleTracker` (`13.7`, 0 allocs).
    """

    var prev: Optional[MutPointer[IdleEntry, MutUnsafeUntrackedOrigin]]
    var next: Optional[MutPointer[IdleEntry, MutUnsafeUntrackedOrigin]]
    var last_active_ns: UInt64
    var stop_source: Optional[MutPointer[StopSource, MutUnsafeUntrackedOrigin]]
    var on_idle_fn: Optional[IdleEvictFn]
    var on_idle_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var _tracker: Optional[MutPointer[IdleTracker, MutUnsafeUntrackedOrigin]]
    var _expired: Bool
    var _linked: Bool

    @inline(.always)
    def __init__(out self):
        self.prev = None
        self.next = None
        self.last_active_ns = 0
        self.stop_source = None
        self.on_idle_fn = None
        self.on_idle_ctx = MutOpaquePointer[MutUnsafeUntrackedOrigin](
            unsafe_from_address=8
        )
        self._tracker = None
        self._expired = False
        self._linked = False

    @inline(.always)
    def __init__(out self, mut stop_source: StopSource):
        self.prev = None
        self.next = None
        self.last_active_ns = 0
        self.stop_source = Optional(
            Pointer(to=stop_source).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
        )
        self.on_idle_fn = None
        self.on_idle_ctx = MutOpaquePointer[MutUnsafeUntrackedOrigin](
            unsafe_from_address=8
        )
        self._tracker = None
        self._expired = False
        self._linked = False

    @inline(.always)
    def __init__(
        out self,
        on_idle_fn: IdleEvictFn,
        on_idle_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ):
        self.prev = None
        self.next = None
        self.last_active_ns = 0
        self.stop_source = None
        self.on_idle_fn = Optional(on_idle_fn)
        self.on_idle_ctx = on_idle_ctx
        self._tracker = None
        self._expired = False
        self._linked = False

    @inline(.always)
    def is_expired(self) -> Bool:
        return self._expired

    @inline(.always)
    def is_linked(self) -> Bool:
        return self._linked

    @inline(.always)
    def touch(mut self, now_ns: UInt64):
        """Refreshes activity timestamp & moves this entry to MRU tail in O(1).
        """
        if self._linked:
            if case .some(tr) = self._tracker:
                tr[].touch(self, now_ns)

    @inline(.always)
    def touch[I: Io](mut self, mut io: I):
        self.touch(io.worker().now_ns())

    @inline(.always)
    def unlink(mut self):
        """Detaches this entry from its `IdleTracker` in O(1)."""
        if self._linked:
            if case .some(tr) = self._tracker:
                tr[].unregister(self)

    def __deinit__(deinit self):
        self.unlink()


struct IdleTracker(Deinitable, not Movable):
    """Intrusive O(1) idle connection evictor backed by a single `TimingWheel` timer (`13.7`).

    Maintains an intrusive doubly-linked LRU list sorted by `last_active_ns`
    and schedules at most ONE `TimerNode` on the shard's `TimingWheel`,
    regardless of how many connections are tracked (0 heap allocations, O(1)
    `register`, `touch`, `unregister`, and amortized O(1) eviction).
    """

    var _timer_hdr: IntrusiveOpHeader  # Offset 0 ABI overlay!
    var _timer_node: TimerNode
    var _timer_armed: Bool
    var _head: Optional[MutPointer[IdleEntry, MutUnsafeUntrackedOrigin]]
    var _tail: Optional[MutPointer[IdleEntry, MutUnsafeUntrackedOrigin]]
    var _count: Int
    var _evicted_count: Int
    var _idle_timeout_ns: UInt64
    var _cancel_timer_fn: Optional[
        def(
            MutOpaquePointer[MutUnsafeUntrackedOrigin],
            MutPointer[TimerNode, MutUnsafeUntrackedOrigin],
        ) thin -> None
    ]
    var _cancel_shard_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin]

    def __init__(out self, idle_timeout: Duration):
        self._timer_hdr = IntrusiveOpHeader(OpKind.TIMEOUT, Self._on_timer)
        self._timer_node = TimerNode()
        self._timer_armed = False
        self._head = None
        self._tail = None
        self._count = 0
        self._evicted_count = 0
        var ns = idle_timeout.as_ns()
        self._idle_timeout_ns = ns if ns > 0 else UInt64(1)
        self._cancel_timer_fn = None
        self._cancel_shard_ptr = MutOpaquePointer[MutUnsafeUntrackedOrigin](
            unsafe_from_address=8
        )

    @inline(.always)
    def active_count(self) -> Int:
        _clobber_idle_tracker(self)
        return self._count

    @inline(.always)
    def evicted_count(self) -> Int:
        _clobber_idle_tracker(self)
        return self._evicted_count

    @inline(.always)
    def idle_timeout(self) -> Duration:
        return Duration(self._idle_timeout_ns)

    @inline(.always)
    def is_timer_armed(self) -> Bool:
        _clobber_idle_tracker(self)
        return self._timer_armed

    @inline(.always)
    def _unlink_node(
        mut self, node: MutPointer[IdleEntry, MutUnsafeUntrackedOrigin]
    ):
        var prev_opt = node[].prev
        var next_opt = node[].next
        if case .some(p) = prev_opt:
            p[].next = next_opt
        else:
            self._head = next_opt
        if case .some(n) = next_opt:
            n[].prev = prev_opt
        else:
            self._tail = prev_opt
        node[].prev = None
        node[].next = None
        node[]._linked = False
        if self._count > 0:
            self._count -= 1

    @inline(.always)
    def _push_back_node(
        mut self, node: MutPointer[IdleEntry, MutUnsafeUntrackedOrigin]
    ):
        node[].prev = self._tail
        node[].next = None
        if case .some(t) = self._tail:
            t[].next = Optional(node)
        else:
            self._head = Optional(node)
        self._tail = Optional(node)
        node[]._linked = True
        self._count += 1

    @inline(.always)
    def _arm_timer(mut self, mut worker: WorkerHandle, delay_ns: UInt64):
        if self._timer_armed:
            return
        self._timer_hdr.next = None
        self._timer_hdr.res = 0
        self._timer_hdr.flags = 0
        self._timer_hdr.op_kind = OpKind.TIMEOUT
        self._timer_hdr.state = OpStateCode.SUBMITTED
        self._timer_node.reset()
        var hdr_ptr = Pointer(to=self._timer_hdr).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._timer_node.header = Optional(hdr_ptr)
        var tn_ptr = Pointer(to=self._timer_node).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._cancel_timer_fn = Optional(worker.cancel_timer_fn)
        self._cancel_shard_ptr = worker.shard_ptr
        self._timer_armed = True
        _clobber_idle_tracker(self)
        worker.schedule_timer(tn_ptr, delay_ns)
        _clobber_idle_tracker(self)

    @inline(.always)
    def _cancel_timer_if_armed(mut self):
        if not self._timer_armed:
            return
        self._timer_armed = False
        if case .some(cancel_fn) = self._cancel_timer_fn:
            var tn_ptr = Pointer(to=self._timer_node).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            cancel_fn(self._cancel_shard_ptr, tn_ptr)
        self._timer_node.header = None

    @staticmethod
    def _on_timer(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var tracker = op.unsafe_bitcast[Self]()
        tracker[]._timer_armed = False
        _ = tracker[].evict_expired(worker)

    def register(mut self, mut entry: IdleEntry, mut worker: WorkerHandle):
        """Inserts `entry` at MRU tail and arms the single shared timer if idle.
        """
        _clobber_idle_tracker(self)
        if entry._linked:
            entry.unlink()
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var node = Pointer(to=entry).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        node[].last_active_ns = worker.now_ns()
        node[]._expired = False
        node[]._tracker = Optional(self_ptr)
        self._push_back_node(node)
        if not self._timer_armed:
            self._arm_timer(worker, self._idle_timeout_ns)
        _clobber_idle_tracker(self)

    def register[I: Io](mut self, mut entry: IdleEntry, mut io: I):
        self.register(entry, io.worker())

    def register(
        mut self,
        mut entry: IdleEntry,
        mut stop_source: StopSource,
        mut worker: WorkerHandle,
    ):
        entry.stop_source = Optional(
            Pointer(to=stop_source).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
        )
        self.register(entry, worker)

    def register[
        I: Io
    ](mut self, mut entry: IdleEntry, mut stop_source: StopSource, mut io: I):
        self.register(entry, stop_source, io.worker())

    @inline(.always)
    def touch(mut self, mut entry: IdleEntry, now_ns: UInt64):
        """O(1) MRU refresh without touching `TimingWheel`."""
        _clobber_idle_tracker(self)
        if not entry._linked:
            return
        var node = Pointer(to=entry).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        node[].last_active_ns = now_ns
        if case .some(t) = self._tail:
            if Int(t) == Int(node):
                return
        self._unlink_node(node)
        self._push_back_node(node)
        _clobber_idle_tracker(self)

    @inline(.always)
    def touch[I: Io](mut self, mut entry: IdleEntry, mut io: I):
        self.touch(entry, io.worker().now_ns())

    @inline(.always)
    def unregister(mut self, mut entry: IdleEntry):
        """O(1) detach; cancels the shared timer when the last entry leaves."""
        _clobber_idle_tracker(self)
        if not entry._linked:
            return
        var node = Pointer(to=entry).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._unlink_node(node)
        node[]._tracker = None
        if self._count == 0 and self._timer_armed:
            self._cancel_timer_if_armed()
        _clobber_idle_tracker(self)

    def evict_expired(mut self, mut worker: WorkerHandle) -> Int:
        """Evicts all entries idle for `>= idle_timeout`, firing stop sources & callbacks.
        """
        _clobber_idle_tracker(self)
        var now_ns = worker.now_ns()
        var evicted = 0
        while case .some(var head) = self._head:
            var last_ns = head[].last_active_ns
            var elapsed = now_ns - last_ns if now_ns >= last_ns else UInt64(0)
            if elapsed < self._idle_timeout_ns:
                break
            self._unlink_node(head)
            head[]._tracker = None
            head[]._expired = True
            self._evicted_count += 1
            evicted += 1
            var ss_opt = head[].stop_source
            var cb_opt = head[].on_idle_fn
            var cb_ctx = head[].on_idle_ctx
            _clobber_idle_tracker(self)
            if case .some(ss_ptr) = ss_opt:
                _ = ss_ptr[].request_stop(worker)
            if case .some(cb) = cb_opt:
                cb(cb_ctx, worker)
            _clobber_idle_tracker(self)

        if case .some(next_head) = self._head:
            if not self._timer_armed:
                var last_ns = next_head[].last_active_ns
                var elapsed = now_ns - last_ns if now_ns >= last_ns else UInt64(
                    0
                )
                var rem = (
                    self._idle_timeout_ns - elapsed if self._idle_timeout_ns
                    > elapsed else UInt64(1)
                )
                self._arm_timer(worker, rem)
        return evicted

    def evict_expired[I: Io](mut self, mut io: I) -> Int:
        return self.evict_expired(io.worker())

    def __deinit__(deinit self):
        _clobber_idle_tracker(self)
        self._cancel_timer_if_armed()
        var cur = self._head
        while case .some(node) = cur:
            var nxt = node[].next
            node[].prev = None
            node[].next = None
            node[]._linked = False
            node[]._tracker = None
            cur = nxt
