"""Layer 5 monomorphized async `File[Fd]` API (`open`, `OpenOptions`, `read_at`, `write_at`, `sync_all`)."""

from std.builtin.rebind import downcast
from std.ffi import c_int
from std.memory import (
    ImmPointer,
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    forget_deinit,
)
from std.sys import CompilationTarget, inlined_assembly

from perno.core.algebra import ComposableSender
from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    WorkerHandle,
)
from perno.core.stop import (
    OptionalStopSlot,
    StopAwareSender,
    StopTokenProvider,
)
from perno.core.traits import OperationState, Receiver, Sender
from perno.io.blocking import run_blocking
from perno.io.tcp import _int32_to_fd
from perno.io.traits import Io, ProactorIo
from perno.proactor.sim import SimProactor
from perno.proactor.traits import Proactor
from perno.sys.posix import (
    S_IFDIR,
    S_IFLNK,
    S_IFMT,
    S_IFREG,
    closedir as posix_closedir,
    dirent_name,
    errno_val,
    fstat as posix_fstat,
    ftruncate as posix_ftruncate,
    lstat as posix_lstat,
    mkdir as posix_mkdir,
    opendir as posix_opendir,
    readdir as posix_readdir,
    rename as posix_rename,
    rmdir as posix_rmdir,
    sendfile as posix_sendfile,
    set_errno_val,
    stat as posix_stat,
    stat_t,
    unlink as posix_unlink,
)
from perno.sys.socket import (
    O_APPEND,
    O_CLOEXEC,
    O_CREAT,
    O_RDONLY,
    O_RDWR,
    O_TRUNC,
    O_WRONLY,
    open_file,
)


@inline(.always)
def _fs_fd_to_int32[Fd: TrivialRegisterPassable](fd: Fd) -> Int32:
    return rebind[Int32](fd)


@fieldwise_init
struct FileMetadata(Defaultable, Equatable, TrivialRegisterPassable, Writable):
    """POSIX / simulated file metadata (`stat` / `fstat` result)."""

    var size: Int64
    var mtime_ns: Int64
    var mode: UInt32

    def __init__(out self):
        self.size = 0
        self.mtime_ns = 0
        self.mode = 0

    @staticmethod
    @inline(.always)
    def from_stat(st: stat_t) -> Self:
        var mtime = (
            st.st_mtime_sec() * Int64(1_000_000_000) + st.st_mtime_nsec()
        )
        return Self(st.st_size(), mtime, st.st_mode())

    @inline(.always)
    def is_dir(self) -> Bool:
        """Returns `True` if the entry is a directory."""
        return (self.mode & S_IFMT) == S_IFDIR

    @inline(.always)
    def is_file(self) -> Bool:
        """Returns `True` if the entry is a regular file."""
        return (self.mode & S_IFMT) == S_IFREG

    @inline(.always)
    def is_symlink(self) -> Bool:
        """Returns `True` if the entry is a symbolic link."""
        return (self.mode & S_IFMT) == S_IFLNK


struct _OpenReq(Movable):
    var path: String
    var flags: c_int
    var mode: c_int

    def __init__(out self, path: String, flags: c_int, mode: c_int):
        self.path = path.copy()
        self.flags = flags
        self.mode = mode


def _blocking_open(ctx: MutOpaquePointer[MutUntrackedOrigin]) -> Int64:
    var req = ctx.unsafe_bitcast[_OpenReq]()
    while True:
        var raw_fd = open_file(req[].path, req[].flags, req[].mode)
        if raw_fd >= 0:
            return Int64(raw_fd)
        var err = IoError.from_errno(errno_val())
        if err == IoError.INTR:
            continue
        return Int64(err.code)


struct _StatReq(Movable):
    var path: String
    var st: stat_t

    def __init__(out self, path: String):
        self.path = path.copy()
        self.st = stat_t()


def _blocking_stat(ctx: MutOpaquePointer[MutUntrackedOrigin]) -> Int64:
    var req = ctx.unsafe_bitcast[_StatReq]()
    while True:
        var rc = posix_stat(req[].path, Pointer(to=req[].st))
        if rc == 0:
            return 0
        var err = IoError.from_errno(errno_val())
        if err == IoError.INTR:
            continue
        return Int64(err.code)


def _blocking_lstat(ctx: MutOpaquePointer[MutUntrackedOrigin]) -> Int64:
    var req = ctx.unsafe_bitcast[_StatReq]()
    while True:
        var rc = posix_lstat(req[].path, Pointer(to=req[].st))
        if rc == 0:
            return 0
        var err = IoError.from_errno(errno_val())
        if err == IoError.INTR:
            continue
        return Int64(err.code)


struct _MkdirReq(Movable):
    var path: String
    var mode: Int

    def __init__(out self, path: String, mode: Int):
        self.path = path.copy()
        self.mode = mode


def _blocking_mkdir(ctx: MutOpaquePointer[MutUntrackedOrigin]) -> Int64:
    var req = ctx.unsafe_bitcast[_MkdirReq]()
    while True:
        var rc = posix_mkdir(req[].path, req[].mode)
        if rc == 0:
            return 0
        var err = IoError.from_errno(errno_val())
        if err == IoError.INTR:
            continue
        return Int64(err.code)


struct _PathReq(Movable):
    var path: String

    def __init__(out self, path: String):
        self.path = path.copy()


def _blocking_rmdir(ctx: MutOpaquePointer[MutUntrackedOrigin]) -> Int64:
    var req = ctx.unsafe_bitcast[_PathReq]()
    while True:
        var rc = posix_rmdir(req[].path)
        if rc == 0:
            return 0
        var err = IoError.from_errno(errno_val())
        if err == IoError.INTR:
            continue
        return Int64(err.code)


def _blocking_unlink(ctx: MutOpaquePointer[MutUntrackedOrigin]) -> Int64:
    var req = ctx.unsafe_bitcast[_PathReq]()
    while True:
        var rc = posix_unlink(req[].path)
        if rc == 0:
            return 0
        var err = IoError.from_errno(errno_val())
        if err == IoError.INTR:
            continue
        return Int64(err.code)


struct _RenameReq(Movable):
    var src: String
    var dst: String

    def __init__(out self, src: String, dst: String):
        self.src = src.copy()
        self.dst = dst.copy()


def _blocking_rename(ctx: MutOpaquePointer[MutUntrackedOrigin]) -> Int64:
    var req = ctx.unsafe_bitcast[_RenameReq]()
    while True:
        var rc = posix_rename(req[].src, req[].dst)
        if rc == 0:
            return 0
        var err = IoError.from_errno(errno_val())
        if err == IoError.INTR:
            continue
        return Int64(err.code)


struct _FtruncateReq(TrivialRegisterPassable):
    var fd: c_int
    var size: Int64

    def __init__(out self, fd: c_int, size: Int64):
        self.fd = fd
        self.size = size


def _blocking_ftruncate(ctx: MutOpaquePointer[MutUntrackedOrigin]) -> Int64:
    var req = ctx.unsafe_bitcast[_FtruncateReq]()
    while True:
        var rc = posix_ftruncate(req[].fd, req[].size)
        if rc == 0:
            return 0
        var err = IoError.from_errno(errno_val())
        if err == IoError.INTR:
            continue
        return Int64(err.code)


struct _ReadDirReq(Movable):
    var path: String
    var out: MutPointer[List[String], MutUntrackedOrigin]

    def __init__(
        out self,
        path: String,
        out_ptr: MutPointer[List[String], MutUntrackedOrigin],
    ):
        self.path = path.copy()
        self.out = out_ptr


def _blocking_read_dir(ctx: MutOpaquePointer[MutUntrackedOrigin]) -> Int64:
    var req = ctx.unsafe_bitcast[_ReadDirReq]()
    guard case .some(dir) = posix_opendir(req[].path) else:
        return Int64(IoError.from_errno(errno_val()).code)
    var err_code: Int64 = 0
    while True:
        set_errno_val(0)
        if case .some(ent) = posix_readdir(dir):
            var name = dirent_name(ent)
            if name != "." and name != "..":
                req[].out[].append(name^)
        else:
            var e = errno_val()
            if e != 0:
                if IoError.from_errno(e) == IoError.INTR:
                    continue
                err_code = Int64(IoError.from_errno(e).code)
            break
    _ = posix_closedir(dir)
    return err_code


def _sim_probe_file_size[I: Io](mut io: I, fd: I.Fd) raises IoError -> Int64:
    """Determines virtual file length under generic simulated `Io` via 1-byte `io_file_read` probes.
    """
    var b: UInt8 = 0
    var ptr = Pointer(to=b).unsafe_origin_cast[MutUntrackedOrigin]()
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](ptr)
    var first = io.io_file_read(fd, ptr, 1, Int64(0))
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](ptr)
    if first <= 0:
        _ = b
        return 0
    var lo: Int64 = 0
    var hi: Int64 = 1
    while True:
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_file_read(fd, ptr, 1, hi)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        if n <= 0:
            break
        lo = hi
        hi *= 2
    while lo + 1 < hi:
        var mid = lo + (hi - lo) // 2
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_file_read(fd, ptr, 1, mid)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        if n > 0:
            lo = mid
        else:
            hi = mid
    _ = b
    return hi


struct OpenOptions(Copyable, Defaultable, Movable):
    """Builder for POSIX file open flags and creation mode."""

    var read: Bool
    var write: Bool
    var create: Bool
    var truncate: Bool
    var append: Bool
    var mode: c_int

    def __init__(out self):
        self.read = True
        self.write = False
        self.create = False
        self.truncate = False
        self.append = False
        self.mode = c_int(0o644)

    @staticmethod
    @inline(.always)
    def read_only() -> Self:
        """Opens an existing file for reading only (`O_RDONLY`)."""
        return Self()

    @staticmethod
    @inline(.always)
    def write_create() -> Self:
        """Opens or creates a file for writing, truncating existing contents."""
        return (
            Self()
            .with_read(False)
            .with_write(True)
            .with_create(True)
            .with_truncate(True)
        )

    @staticmethod
    @inline(.always)
    def read_write_create() -> Self:
        """Opens or creates a file for reading and writing, truncating existing contents.
        """
        return (
            Self()
            .with_read(True)
            .with_write(True)
            .with_create(True)
            .with_truncate(True)
        )

    @staticmethod
    @inline(.always)
    def append_create() -> Self:
        """Opens or creates a file for appending (`O_WRONLY | O_CREAT | O_APPEND`).
        """
        return (
            Self()
            .with_read(False)
            .with_write(True)
            .with_create(True)
            .with_append(True)
        )

    def with_read(self, enabled: Bool = True) -> Self:
        var copy_self = self.copy()
        copy_self.read = enabled
        return copy_self^

    def with_write(self, enabled: Bool = True) -> Self:
        var copy_self = self.copy()
        copy_self.write = enabled
        return copy_self^

    def with_create(self, enabled: Bool = True) -> Self:
        var copy_self = self.copy()
        copy_self.create = enabled
        return copy_self^

    def with_truncate(self, enabled: Bool = True) -> Self:
        var copy_self = self.copy()
        copy_self.truncate = enabled
        return copy_self^

    def with_append(self, enabled: Bool = True) -> Self:
        var copy_self = self.copy()
        copy_self.append = enabled
        return copy_self^

    def with_mode(self, mode: c_int) -> Self:
        var copy_self = self.copy()
        copy_self.mode = mode
        return copy_self^

    @inline(.always)
    def with_mode(self, mode: Int) -> Self:
        return self.with_mode(c_int(mode))

    def to_posix_flags(self) -> c_int:
        var flags: c_int
        if self.read and self.write:
            flags = O_RDWR
        elif self.write:
            flags = O_WRONLY
        else:
            flags = O_RDONLY
        if self.create:
            flags |= O_CREAT
        if self.truncate:
            flags |= O_TRUNC
        if self.append:
            flags |= O_APPEND
        flags |= O_CLOEXEC
        return flags


# ===-----------------------------------------------------------------------===#
# Layer-0 File Senders (Zero Vtables)
# ===-----------------------------------------------------------------------===#


struct FileReadAtOp[P: Proactor, R: Receiver](not Movable, OperationState):
    var header: IntrusiveOpHeader
    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
    var buf: MutPointer[UInt8, MutUntrackedOrigin]
    var length: Int
    var offset: Int64
    var recv: MaybeUninit[Self.R]
    var has_recv: Bool
    var stopped: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
        length: Int,
        offset: Int64,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.READ_AT, Self._on_complete)
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length
        self.offset = offset
        self.recv = MaybeUninit[Self.R](recv^)
        self.has_recv = True
        self.stopped = False
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        self_ptr[].stopped = True
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            self_ptr[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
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
        self.proactor[].submit_file_read(
            hdr_ptr, self.fd, self.buf, self.length, self.offset, worker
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
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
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


struct FileReadAtSender[P: Proactor](ComposableSender, StopAwareSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = FileReadAtOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
    var buf: MutPointer[UInt8, MutUntrackedOrigin]
    var length: Int
    var offset: Int64

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
        length: Int,
        offset: Int64,
    ):
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length
        self.offset = offset

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self.proactor,
            self.fd,
            self.buf,
            self.length,
            self.offset,
            receiver^,
        )


struct FileWriteAtOp[P: Proactor, R: Receiver](not Movable, OperationState):
    var header: IntrusiveOpHeader
    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
    var buf: ImmPointer[UInt8, ImmUntrackedOrigin]
    var length: Int
    var offset: Int64
    var recv: MaybeUninit[Self.R]
    var has_recv: Bool
    var stopped: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
        buf: ImmPointer[UInt8, ImmUntrackedOrigin],
        length: Int,
        offset: Int64,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.WRITE_AT, Self._on_complete)
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length
        self.offset = offset
        self.recv = MaybeUninit[Self.R](recv^)
        self.has_recv = True
        self.stopped = False
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        self_ptr[].stopped = True
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            self_ptr[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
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
        self.proactor[].submit_file_write(
            hdr_ptr, self.fd, self.buf, self.length, self.offset, worker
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
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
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


struct FileWriteAtSender[P: Proactor](ComposableSender, StopAwareSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = FileWriteAtOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
    var buf: ImmPointer[UInt8, ImmUntrackedOrigin]
    var length: Int
    var offset: Int64

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
        buf: ImmPointer[UInt8, ImmUntrackedOrigin],
        length: Int,
        offset: Int64,
    ):
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length
        self.offset = offset

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self.proactor,
            self.fd,
            self.buf,
            self.length,
            self.offset,
            receiver^,
        )


struct FileSyncOp[P: Proactor, R: Receiver](not Movable, OperationState):
    var header: IntrusiveOpHeader
    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
    var full_sync: Bool
    var recv: MaybeUninit[Self.R]
    var has_recv: Bool
    var stopped: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
        full_sync: Bool,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.FSYNC, Self._on_complete)
        self.proactor = proactor
        self.fd = fd
        self.full_sync = full_sync
        self.recv = MaybeUninit[Self.R](recv^)
        self.has_recv = True
        self.stopped = False
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        self_ptr[].stopped = True
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            self_ptr[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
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
        self.proactor[].submit_fsync(hdr_ptr, self.fd, self.full_sync, worker)
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                self.header.state != OpStateCode.DONE
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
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


struct FileSyncSender[P: Proactor](ComposableSender, StopAwareSender):
    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = FileSyncOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
    var full_sync: Bool

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
        full_sync: Bool = True,
    ):
        self.proactor = proactor
        self.fd = fd
        self.full_sync = full_sync

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self.proactor, self.fd, self.full_sync, receiver^)


# ===-----------------------------------------------------------------------===#
# Layer-5 Monomorphized `File[Fd]`
# ===-----------------------------------------------------------------------===#


struct File[Fd: TrivialRegisterPassable = Int32](Movable):
    """Monomorphized async file handle supporting Layer 0 Senders & Layer 5 `Io`.
    """

    var fd: Self.Fd
    var _closed: Bool

    def __init__(out self, fd: Self.Fd):
        self.fd = fd
        self._closed = False

    def __init__(out self, *, deinit move: Self):
        self.fd = move.fd
        self._closed = move._closed

    @staticmethod
    def from_fd(fd: Self.Fd) -> Self:
        return Self(fd)

    @staticmethod
    def open(
        path: String, flags: c_int, mode: c_int = 0o644
    ) raises IoError -> Self:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var raw_fd = open_file(path, flags, mode)
            if raw_fd < 0:
                raise IoError.from_errno(errno_val())
            return Self(_int32_to_fd[Self.Fd](Int32(raw_fd)))
        else:
            raise IoError.NOT_SUPPORTED

    @staticmethod
    def open(path: String, opts: OpenOptions) raises IoError -> Self:
        return Self.open(path, opts.to_posix_flags(), opts.mode)

    @staticmethod
    def open[
        I: Io
    ](
        mut io: I, path: String, flags: c_int, mode: c_int = 0o644
    ) raises IoError -> File[I.Fd]:
        """Opens a file via `io` (supports both POSIX backends and `SimProactor` virtual FS).
        """
        return File[I.Fd](io.io_file_open(path, flags, mode))

    @staticmethod
    def open[
        I: Io
    ](mut io: I, path: String, opts: OpenOptions) raises IoError -> File[I.Fd]:
        """Opens a file using `OpenOptions` via `io`."""
        return File[I.Fd](
            io.io_file_open(path, opts.to_posix_flags(), opts.mode)
        )

    @staticmethod
    @inline(.always)
    def create[I: Io](mut io: I, path: String) raises IoError -> File[I.Fd]:
        """Creates/truncates a read-write file via `io`."""
        return File.open(io, path, OpenOptions.read_write_create())

    @staticmethod
    @inline(.always)
    def open_read[I: Io](mut io: I, path: String) raises IoError -> File[I.Fd]:
        """Opens an existing file read-only via `io`."""
        return File.open(io, path, OpenOptions.read_only())

    @staticmethod
    def open_async[
        I: Io
    ](
        mut io: I, path: String, flags: c_int, mode: c_int = 0o644
    ) raises IoError -> File[I.Fd]:
        """Opens a file off the reactor thread via `run_blocking` (virtual FS in sim).
        """
        if io.io_is_simulated():
            return File[I.Fd](io.io_file_open(path, flags, mode))
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var req = _OpenReq(path, flags, mode)
            var ctx = (
                Pointer(to=req)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            try:
                var rc = run_blocking(io, _blocking_open, ctx)
                _ = req
                return File[I.Fd](_int32_to_fd[I.Fd](Int32(rc)))
            except err:
                _ = req
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    @staticmethod
    def open_async[
        I: Io
    ](
        mut io: I,
        path: String,
        opts: OpenOptions = OpenOptions.read_only(),
    ) raises IoError -> File[I.Fd]:
        """Opens a file using `OpenOptions` off the reactor thread via `run_blocking`.
        """
        return File.open_async(io, path, opts.to_posix_flags(), opts.mode)

    def read_at_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        offset: Int64,
        buf: MutPointer[UInt8, _],
        length: Int,
    ) -> FileReadAtSender[P] where (P.Fd == Self.Fd):
        var pp = Pointer(to=proactor).unsafe_origin_cast[MutUntrackedOrigin]()
        return FileReadAtSender[P](
            pp,
            rebind[P.Fd](self.fd),
            buf.unsafe_origin_cast[MutUntrackedOrigin](),
            length,
            offset,
        )

    @inline(.always)
    def read_at_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        offset: Int64,
        buf: Span[mut=True, UInt8, _],
    ) -> FileReadAtSender[P] where (P.Fd == Self.Fd):
        return self.read_at_sender(proactor, offset, buf.unsafe_ptr(), len(buf))

    @inline(.always)
    def read_at_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        offset: Int,
        buf: Span[mut=True, UInt8, _],
    ) -> FileReadAtSender[P] where (P.Fd == Self.Fd):
        return self.read_at_sender(
            proactor, Int64(offset), buf.unsafe_ptr(), len(buf)
        )

    def write_at_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        offset: Int64,
        buf: ImmPointer[UInt8, _],
        length: Int,
    ) -> FileWriteAtSender[P] where (P.Fd == Self.Fd):
        var pp = Pointer(to=proactor).unsafe_origin_cast[MutUntrackedOrigin]()
        return FileWriteAtSender[P](
            pp,
            rebind[P.Fd](self.fd),
            buf.unsafe_origin_cast[ImmUntrackedOrigin](),
            length,
            offset,
        )

    @inline(.always)
    def write_at_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        offset: Int64,
        data: Span[UInt8, _],
    ) -> FileWriteAtSender[P] where (P.Fd == Self.Fd):
        return self.write_at_sender(
            proactor,
            offset,
            data.unsafe_ptr().unsafe_mut_cast[False](),
            len(data),
        )

    @inline(.always)
    def write_at_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        offset: Int,
        data: Span[UInt8, _],
    ) -> FileWriteAtSender[P] where (P.Fd == Self.Fd):
        return self.write_at_sender(
            proactor,
            Int64(offset),
            data.unsafe_ptr().unsafe_mut_cast[False](),
            len(data),
        )

    @inline(.always)
    def write_at_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        offset: Int64,
        data: StringSpan,
    ) -> FileWriteAtSender[P] where (P.Fd == Self.Fd):
        return self.write_at_sender(proactor, offset, data.as_bytes())

    @inline(.always)
    def write_at_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        offset: Int,
        data: StringSpan,
    ) -> FileWriteAtSender[P] where (P.Fd == Self.Fd):
        return self.write_at_sender(proactor, Int64(offset), data.as_bytes())

    def fsync_sender[
        P: Proactor
    ](self, mut proactor: P, full_sync: Bool = True) -> FileSyncSender[
        P
    ] where (P.Fd == Self.Fd):
        var pp = Pointer(to=proactor).unsafe_origin_cast[MutUntrackedOrigin]()
        return FileSyncSender[P](pp, rebind[P.Fd](self.fd), full_sync)

    @inline(.always)
    def closing[
        io_origin: MutOrigin, //, I: Io
    ](var self, ref[io_origin] io: I) -> ClosingFile[
        io_origin=io_origin, I=I
    ] where (I.Fd == Self.Fd):
        """Moves this file into a linear `with` guard closing the FD on normal and `raise` exits.
        """
        var f = File[I.Fd](rebind[I.Fd](self.fd))
        f._closed = self._closed
        return ClosingFile[io_origin=io_origin, I=I](f^, io)

    def read_at[
        I: Io
    ](
        mut self,
        mut io: I,
        offset: Int64,
        buf: MutPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        var ptr = buf.unsafe_origin_cast[MutUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_file_read(rebind[I.Fd](self.fd), ptr, length, offset)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        return n

    @inline(.always)
    def read_at[
        I: Io
    ](
        mut self,
        mut io: I,
        offset: Int64,
        buf: Span[mut=True, UInt8, _],
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        return self.read_at(io, offset, buf.unsafe_ptr(), len(buf))

    @inline(.always)
    def read_at[
        I: Io
    ](
        mut self,
        mut io: I,
        offset: Int,
        buf: Span[mut=True, UInt8, _],
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        return self.read_at(io, Int64(offset), buf.unsafe_ptr(), len(buf))

    def read_exact_at[
        I: Io
    ](
        mut self,
        mut io: I,
        offset: Int64,
        buf: Span[mut=True, UInt8, _],
    ) raises IoError where (I.Fd == Self.Fd):
        """Reads exactly `len(buf)` bytes starting at `offset`, looping over short reads.
        """
        var done = 0
        var total = len(buf)
        var typed_fd = rebind[I.Fd](self.fd)
        var base_ptr = buf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        while done < total:
            var ptr = base_ptr.unsafe_offset(done)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            var n = io.io_file_read(
                typed_fd, ptr, total - done, offset + Int64(done)
            )
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            if n <= 0:
                raise IoError.EOF
            done += n

    @inline(.always)
    def read_exact_at[
        I: Io
    ](
        mut self,
        mut io: I,
        offset: Int,
        buf: Span[mut=True, UInt8, _],
    ) raises IoError where (I.Fd == Self.Fd):
        self.read_exact_at(io, Int64(offset), buf)

    def write_at[
        I: Io
    ](
        mut self,
        mut io: I,
        offset: Int64,
        buf: ImmPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        var ptr = buf.unsafe_origin_cast[ImmUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_file_write(rebind[I.Fd](self.fd), ptr, length, offset)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        return n

    @inline(.always)
    def write_at[
        I: Io
    ](
        mut self,
        mut io: I,
        offset: Int64,
        data: Span[UInt8, _],
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        return self.write_at(
            io, offset, data.unsafe_ptr().unsafe_mut_cast[False](), len(data)
        )

    @inline(.always)
    def write_at[
        I: Io
    ](
        mut self,
        mut io: I,
        offset: Int,
        data: Span[UInt8, _],
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        return self.write_at(
            io,
            Int64(offset),
            data.unsafe_ptr().unsafe_mut_cast[False](),
            len(data),
        )

    @inline(.always)
    def write_at[
        I: Io
    ](
        mut self,
        mut io: I,
        offset: Int64,
        data: StringSpan,
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        return self.write_at(io, offset, data.as_bytes())

    @inline(.always)
    def write_at[
        I: Io
    ](
        mut self,
        mut io: I,
        offset: Int,
        data: StringSpan,
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        return self.write_at(io, Int64(offset), data.as_bytes())

    def write_all_at[
        I: Io
    ](
        mut self,
        mut io: I,
        offset: Int64,
        data: Span[UInt8, _],
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        """Writes all bytes of `data` starting at `offset`, looping over short writes.
        """
        var done = 0
        var total = len(data)
        var typed_fd = rebind[I.Fd](self.fd)
        var base_ptr = (
            data.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUntrackedOrigin]()
        )
        while done < total:
            var ptr = base_ptr.unsafe_offset(done)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            var n = io.io_file_write(
                typed_fd, ptr, total - done, offset + Int64(done)
            )
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            if n <= 0:
                raise IoError.IO
            done += n
        return done

    @inline(.always)
    def write_all_at[
        I: Io
    ](
        mut self,
        mut io: I,
        offset: Int,
        data: Span[UInt8, _],
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        return self.write_all_at(io, Int64(offset), data)

    @inline(.always)
    def write_all_at[
        I: Io
    ](
        mut self,
        mut io: I,
        offset: Int64,
        data: StringSpan,
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        return self.write_all_at(io, offset, data.as_bytes())

    @inline(.always)
    def write_all_at[
        I: Io
    ](
        mut self,
        mut io: I,
        offset: Int,
        data: StringSpan,
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        return self.write_all_at(io, Int64(offset), data.as_bytes())

    def metadata[
        origin: MutOrigin
    ](
        self, mut io: ProactorIo[origin=origin, P=SimProactor]
    ) raises IoError -> FileMetadata where (Int32 == Self.Fd):
        """Returns virtual file metadata directly via `SimProactor.file_size`.
        """
        if self._closed:
            raise IoError.BADF
        var sz = io.proactor_ptr()[].file_size(_fs_fd_to_int32(self.fd))
        return FileMetadata(Int64(sz), Int64(0), S_IFREG | UInt32(0o644))

    def metadata[
        I: Io
    ](self, mut io: I) raises IoError -> FileMetadata where I.Fd == Self.Fd:
        """Returns file metadata via inline `fstat` (or virtual size in `SimProactor`).
        """
        if self._closed:
            raise IoError.BADF
        if io.io_is_simulated():
            var sz = _sim_probe_file_size(io, rebind[I.Fd](self.fd))
            return FileMetadata(sz, Int64(0), S_IFREG | UInt32(0o644))
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var st = stat_t()
            while True:
                var rc = posix_fstat(
                    c_int(_fs_fd_to_int32(self.fd)), Pointer(to=st)
                )
                if rc == 0:
                    return FileMetadata.from_stat(st)
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    @inline(.always)
    def size[
        origin: MutOrigin
    ](
        self, mut io: ProactorIo[origin=origin, P=SimProactor]
    ) raises IoError -> Int64 where (Int32 == Self.Fd):
        """Returns virtual file size directly via `SimProactor.file_size`."""
        return self.metadata(io).size

    @inline(.always)
    def size[
        I: Io
    ](self, mut io: I) raises IoError -> Int64 where I.Fd == Self.Fd:
        """Returns file byte length via `fstat` (or virtual size in `SimProactor`).
        """
        return self.metadata(io).size

    def set_len[
        I: Io
    ](mut self, mut io: I, size: Int64) raises IoError where I.Fd == Self.Fd:
        """Truncates or extends the file to `size` bytes via off-reactor `ftruncate`.
        """
        if self._closed:
            raise IoError.BADF
        if size < 0:
            raise IoError.INVAL
        if io.io_is_simulated():
            raise IoError.NOT_SUPPORTED
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var req = _FtruncateReq(c_int(_fs_fd_to_int32(self.fd)), size)
            var ctx = (
                Pointer(to=req)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            try:
                _ = run_blocking(io, _blocking_ftruncate, ctx)
                _ = req
            except err:
                _ = req
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    @inline(.always)
    def set_len[
        I: Io
    ](mut self, mut io: I, size: Int) raises IoError where I.Fd == Self.Fd:
        """Truncates or extends the file to `size` bytes via off-reactor `ftruncate`.
        """
        self.set_len(io, Int64(size))

    def read_to_end[
        I: Io
    ](mut self, mut io: I, mut out: List[UInt8]) raises IoError -> Int where (
        I.Fd == Self.Fd
    ):
        """Reads the entire file from offset 0 into `out`, returning bytes appended.
        """
        if self._closed:
            raise IoError.BADF
        var start_len = len(out)
        var hint: Int = 0
        try:
            var sz = self.size(io)
            if sz > 0:
                hint = Int(sz)
        except:
            pass
        if hint > 0:
            out.reserve(start_len + hint + 1)

        var typed_fd = rebind[I.Fd](self.fd)
        var offset: Int64 = 0
        var total_read = 0
        comptime MAX_CHUNK: Int = 65536
        var probe_chunk: Int = 4096
        while True:
            var cur_len = len(out)
            var chunk: Int
            if hint > total_read:
                var rem = hint - total_read
                chunk = rem if rem < MAX_CHUNK else MAX_CHUNK
            else:
                chunk = probe_chunk
            out.resize(cur_len + chunk, UInt8(0))
            var dst_ptr = (
                out.unsafe_ptr()
                .unsafe_offset(cur_len)
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            var n: Int
            try:
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](dst_ptr)
                n = io.io_file_read(typed_fd, dst_ptr, chunk, offset)
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](dst_ptr)
            except err:
                out.resize(cur_len, UInt8(0))
                raise err
            if n <= 0:
                out.resize(cur_len, UInt8(0))
                break
            if n < chunk:
                out.resize(cur_len + n, UInt8(0))
            offset += Int64(n)
            total_read += n
            if total_read >= hint and probe_chunk < MAX_CHUNK:
                probe_chunk *= 2
                if probe_chunk > MAX_CHUNK:
                    probe_chunk = MAX_CHUNK
        return total_read

    def sync_all[
        I: Io
    ](mut self, mut io: I, full_sync: Bool = True) raises IoError where (
        I.Fd == Self.Fd
    ):
        io.io_fsync(rebind[I.Fd](self.fd), full_sync)

    def close[
        I: Io
    ](deinit self, mut io: I) raises IoError where I.Fd == Self.Fd:
        if not self._closed:
            io.io_close(rebind[I.Fd](self.fd))


struct ClosingFile[io_origin: MutOrigin, //, I: Io](
    not Deinitable else (
        "ClosingFile must be consumed via a `with` statement (e.g. `with"
        " file^.closing(io) as f:` so the file FD is closed on normal and"
        " `raise` exits)"
    ),
    Movable,
):
    """Linear, origin-tracked `with` guard closing `File` on normal or `raise` exit.
    """

    var file: File[Self.I.Fd]
    var _io: MutPointer[Self.I, Self.io_origin]

    @inline(.always)
    def __init__[
        Fd: TrivialRegisterPassable
    ](
        out self,
        var file: File[Fd],
        ref[Self.io_origin] io: Self.I,
    ) where (
        Self.I.Fd == Fd
    ):
        var f = File[Self.I.Fd](rebind[Self.I.Fd](file.fd))
        f._closed = file._closed
        self.file = f^
        self._io = Pointer(to=io)

    @inline(.always)
    def __enter__(
        mut self,
    ) -> MutPointer[File[Self.I.Fd], origin_of(self.file)] __accesses(
        none Self.io_origin
    ):
        return Pointer(to=self.file)

    @inline(.always)
    def __exit__(deinit self):
        if not self.file._closed:
            var fd = self.file.fd
            try:
                self._io[].io_close(fd)
            except:
                pass


# ===-----------------------------------------------------------------------===#
# Async Path Operations & Zero-Copy `sendfile_to`
# ===-----------------------------------------------------------------------===#


def metadata[I: Io](mut io: I, path: String) raises IoError -> FileMetadata:
    """Queries filesystem metadata for `path` (following symlinks) off-reactor.
    """
    if io.io_is_simulated():
        raise IoError.NOT_SUPPORTED
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var req = _StatReq(path)
        var ctx = (
            Pointer(to=req)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        try:
            _ = run_blocking(io, _blocking_stat, ctx)
        except err:
            _ = req
            raise err
        var res = FileMetadata.from_stat(req.st)
        _ = req
        return res
    else:
        raise IoError.NOT_SUPPORTED


def symlink_metadata[
    I: Io
](mut io: I, path: String) raises IoError -> FileMetadata:
    """Queries filesystem metadata for `path` without following symlinks (`lstat`).
    """
    if io.io_is_simulated():
        raise IoError.NOT_SUPPORTED
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var req = _StatReq(path)
        var ctx = (
            Pointer(to=req)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        try:
            _ = run_blocking(io, _blocking_lstat, ctx)
        except err:
            _ = req
            raise err
        var res = FileMetadata.from_stat(req.st)
        _ = req
        return res
    else:
        raise IoError.NOT_SUPPORTED


def create_dir[
    I: Io
](mut io: I, path: String, mode: Int = 0o755) raises IoError:
    """Creates a directory at `path` with permissions `mode` off-reactor."""
    if io.io_is_simulated():
        raise IoError.NOT_SUPPORTED
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var req = _MkdirReq(path, mode)
        var ctx = (
            Pointer(to=req)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        try:
            _ = run_blocking(io, _blocking_mkdir, ctx)
            _ = req
        except err:
            _ = req
            raise err
    else:
        raise IoError.NOT_SUPPORTED


@inline(.always)
def create_dir[I: Io](mut io: I, path: String, mode: c_int) raises IoError:
    """Creates a directory at `path` with permissions `mode` off-reactor."""
    create_dir(io, path, Int(mode))


def remove_dir[I: Io](mut io: I, path: String) raises IoError:
    """Removes an empty directory at `path` off-reactor."""
    if io.io_is_simulated():
        raise IoError.NOT_SUPPORTED
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var req = _PathReq(path)
        var ctx = (
            Pointer(to=req)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        try:
            _ = run_blocking(io, _blocking_rmdir, ctx)
            _ = req
        except err:
            _ = req
            raise err
    else:
        raise IoError.NOT_SUPPORTED


def remove_file[I: Io](mut io: I, path: String) raises IoError:
    """Unlinks a file or symlink at `path` off-reactor."""
    if io.io_is_simulated():
        raise IoError.NOT_SUPPORTED
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var req = _PathReq(path)
        var ctx = (
            Pointer(to=req)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        try:
            _ = run_blocking(io, _blocking_unlink, ctx)
            _ = req
        except err:
            _ = req
            raise err
    else:
        raise IoError.NOT_SUPPORTED


def rename[I: Io](mut io: I, src: String, dst: String) raises IoError:
    """Atomically renames `src` to `dst` off-reactor."""
    if io.io_is_simulated():
        raise IoError.NOT_SUPPORTED
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var req = _RenameReq(src, dst)
        var ctx = (
            Pointer(to=req)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        try:
            _ = run_blocking(io, _blocking_rename, ctx)
            _ = req
        except err:
            _ = req
            raise err
    else:
        raise IoError.NOT_SUPPORTED


def read_dir[I: Io](mut io: I, path: String) raises IoError -> List[String]:
    """Lists entry names in directory `path` off-reactor (skipping `.` and `..`).
    """
    if io.io_is_simulated():
        raise IoError.NOT_SUPPORTED
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var out = List[String]()
        var req = _ReadDirReq(
            path, Pointer(to=out).unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var ctx = (
            Pointer(to=req)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        try:
            _ = run_blocking(io, _blocking_read_dir, ctx)
            _ = req
        except err:
            _ = req
            _ = out
            raise err
        return out^
    else:
        raise IoError.NOT_SUPPORTED


comptime _ENOTSOCK_ERR = IoError(
    Int32(-38 if CompilationTarget.is_macos() else -88)
)
comptime _ESPIPE_ERR = IoError(-29)
comptime _EOPNOTSUPP_DARWIN_ERR = IoError(-102)
comptime _SENDFILE_YIELD_SPINS: Int = 2
comptime _SENDFILE_MIN_SLEEP_NS: UInt64 = 50_000
comptime _SENDFILE_MAX_SLEEP_NS: UInt64 = 1_000_000


@inline(.always)
def _is_sendfile_unsupported(err: IoError) -> Bool:
    if (
        err == IoError.NOSYS
        or err == IoError.OPNOTSUPP
        or err == IoError.INVAL
        or err == IoError.NOT_SUPPORTED
        or err == _ENOTSOCK_ERR
        or err == _ESPIPE_ERR
    ):
        return True
    comptime if CompilationTarget.is_macos():
        return err == _EOPNOTSUPP_DARWIN_ERR
    else:
        return False


def _sendfile_bounce[
    I: Io
](
    mut io: I,
    file_fd: I.Fd,
    out_fd: I.Fd,
    offset: Int64,
    count: Int,
) raises IoError -> Int:
    """Heap-buffered `read_at` + `io_send` fallback for `sendfile_to`."""
    if count <= 0:
        return 0
    comptime BOUNCE_CAP: Int = 32768
    var cap = count if count < BOUNCE_CAP else BOUNCE_CAP
    var buf = List[UInt8]()
    buf.resize(cap, UInt8(0))
    var ptr = buf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var sent = 0
    while sent < count:
        var want = count - sent
        if want > cap:
            want = cap
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_file_read(file_fd, ptr, want, offset + Int64(sent))
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        if n <= 0:
            break
        var off = 0
        while off < n:
            var send_ptr = (
                ptr.unsafe_offset(off)
                .unsafe_mut_cast[False]()
                .unsafe_origin_cast[ImmUntrackedOrigin]()
            )
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](send_ptr)
            var w = io.io_send(out_fd, send_ptr, n - off)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](send_ptr)
            if w <= 0:
                _ = buf
                raise IoError.PIPE
            off += w
        sent += n
    _ = buf
    return sent


def sendfile_to[
    I: Io
](
    mut io: I,
    file: File[I.Fd],
    out_fd: I.Fd,
    offset: Int64,
    count: Int,
) raises IoError -> Int:
    """Zero-copy transfers up to `count` bytes from `file` at `offset` to `out_fd`.

    Loops partial transfers and yields/backs off cooperatively on `EAGAIN`.
    Falls back to a `read_at` + `io_send` bounce loop under `SimProactor` or
    when the OS rejects `sendfile` for the given descriptor pair.
    """
    if file._closed:
        raise IoError.BADF
    if offset < 0 or count < 0:
        raise IoError.INVAL
    if count == 0:
        return 0
    if io.io_is_simulated():
        return _sendfile_bounce(io, file.fd, out_fd, offset, count)
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var in_fd = c_int(_fs_fd_to_int32(file.fd))
        var dst_fd = c_int(_fs_fd_to_int32(out_fd))
        var total_sent = 0
        var cur_off = offset
        var eagain_streak = 0
        var backoff_ns = _SENDFILE_MIN_SLEEP_NS
        while total_sent < count:
            var rc = posix_sendfile(dst_fd, in_fd, cur_off, count - total_sent)
            if rc > 0:
                total_sent += rc
                cur_off += Int64(rc)
                eagain_streak = 0
                backoff_ns = _SENDFILE_MIN_SLEEP_NS
                continue
            if rc == 0:
                break
            var err = IoError(Int32(rc))
            if err == IoError.INTR:
                continue
            if err.is_would_block():
                if not io.supports_concurrency():
                    return total_sent + _sendfile_bounce(
                        io, file.fd, out_fd, cur_off, count - total_sent
                    )
                if eagain_streak < _SENDFILE_YIELD_SPINS:
                    io.yield_now()
                else:
                    io.io_sleep_ns(backoff_ns)
                    if backoff_ns < _SENDFILE_MAX_SLEEP_NS:
                        backoff_ns *= 2
                        if backoff_ns > _SENDFILE_MAX_SLEEP_NS:
                            backoff_ns = _SENDFILE_MAX_SLEEP_NS
                eagain_streak += 1
                continue
            if _is_sendfile_unsupported(err):
                return total_sent + _sendfile_bounce(
                    io, file.fd, out_fd, cur_off, count - total_sent
                )
            raise err
        return total_sent
    else:
        return _sendfile_bounce(io, file.fd, out_fd, offset, count)


@inline(.always)
def sendfile_to[
    I: Io
](
    mut io: I,
    file: File[I.Fd],
    out_fd: I.Fd,
    offset: Int,
    count: Int,
) raises IoError -> Int:
    """Zero-copy transfers up to `count` bytes from `file` at `offset` to `out_fd`.
    """
    return sendfile_to(io, file, out_fd, Int64(offset), count)
