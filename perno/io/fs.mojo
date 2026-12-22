"""Layer 5 monomorphized async `File` API (`open`, `OpenOptions`, `read_at`, `write_at`, `sync_all`)."""

from std.builtin.rebind import downcast
from std.collections import Array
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
from perno.core.duration import Duration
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
    StopToken,
    StopTokenProvider,
)
from perno.core.traits import OperationState, Receiver, Sender
from perno.io.traits import Io
from perno.proactor.traits import Proactor, ProactorFileStat
from perno.sys.posix import (
    S_IFDIR,
    S_IFLNK,
    S_IFMT,
    S_IFREG,
    errno_val,
    sendfile as posix_sendfile,
    stat_t,
)
from perno.sys.socket import (
    O_APPEND,
    O_CLOEXEC,
    O_CREAT,
    O_DIRECTORY,
    O_EXCL,
    O_NOFOLLOW,
    O_RDONLY,
    O_RDWR,
    O_TRUNC,
    O_WRONLY,
    open_file,
)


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

    @staticmethod
    @inline(.always)
    def from_proactor_stat(st: ProactorFileStat) -> Self:
        var mtime = st.mtime_sec * Int64(1_000_000_000) + st.mtime_nsec
        return Self(st.size, mtime, st.mode)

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


struct OpenOptions(Copyable, Defaultable, Movable):
    """Builder for POSIX file open flags and creation mode."""

    var read: Bool
    var write: Bool
    var create: Bool
    var truncate: Bool
    var append: Bool
    var no_follow: Bool
    var directory: Bool
    var exclusive: Bool
    var mode: c_int

    def __init__(out self):
        self.read = True
        self.write = False
        self.create = False
        self.truncate = False
        self.append = False
        self.no_follow = False
        self.directory = False
        self.exclusive = False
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

    @staticmethod
    @inline(.always)
    def create_new(mode: Int = 0o600) -> Self:
        """Atomically creates a new file (`O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC`).

        Fails with `IoError.EXIST` if the target path (including a symlink or
        directory) already exists. Defaults to owner-only permissions `0o600`.
        """
        return (
            Self()
            .with_read(True)
            .with_write(True)
            .with_create(True)
            .with_exclusive(True)
            .with_no_follow(True)
            .with_mode(mode)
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

    def with_no_follow(self, enabled: Bool = True) -> Self:
        """Sets `O_NOFOLLOW` so opening a symlink fails with `IoError.LOOP`."""
        var copy_self = self.copy()
        copy_self.no_follow = enabled
        return copy_self^

    def with_directory(self, enabled: Bool = True) -> Self:
        """Sets `O_DIRECTORY` so opening a non-directory fails with `IoError.NOTDIR`.
        """
        var copy_self = self.copy()
        copy_self.directory = enabled
        return copy_self^

    def with_exclusive(self, enabled: Bool = True) -> Self:
        """Sets `O_EXCL` so creating an existing path fails with `IoError.EXIST`.
        """
        var copy_self = self.copy()
        copy_self.exclusive = enabled
        return copy_self^

    def with_create_new(self, enabled: Bool = True) -> Self:
        """Sets both `O_CREAT` and `O_EXCL` (`create_new` semantics)."""
        var copy_self = self.copy()
        copy_self.create = enabled
        copy_self.exclusive = enabled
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
        if self.exclusive:
            flags |= O_EXCL
        if self.truncate:
            flags |= O_TRUNC
        if self.append:
            flags |= O_APPEND
        if self.no_follow:
            flags |= O_NOFOLLOW
        if self.directory:
            flags |= O_DIRECTORY
        flags |= O_CLOEXEC
        return flags


# ===-----------------------------------------------------------------------===#
# Layer-0 File Senders (Zero Vtables)
# ===-----------------------------------------------------------------------===#


struct FileReadAtOp[P: Proactor, R: Receiver](not Movable, OperationState):
    var header: IntrusiveOpHeader
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var length: Int
    var offset: Int64
    var recv: MaybeUninit[Self.R]
    var has_recv: Bool
    var stopped: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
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
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        self_ptr[].stopped = True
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


struct FileReadAtSender[P: Proactor](ComposableSender, StopAwareSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = FileReadAtOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var length: Int
    var offset: Int64

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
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
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]
    var length: Int
    var offset: Int64
    var recv: MaybeUninit[Self.R]
    var has_recv: Bool
    var stopped: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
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
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        self_ptr[].stopped = True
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


struct FileWriteAtSender[P: Proactor](ComposableSender, StopAwareSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = FileWriteAtOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]
    var length: Int
    var offset: Int64

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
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
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var full_sync: Bool
    var recv: MaybeUninit[Self.R]
    var has_recv: Bool
    var stopped: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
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
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        self_ptr[].stopped = True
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


struct FileSyncSender[P: Proactor](ComposableSender, StopAwareSender):
    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = FileSyncOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var full_sync: Bool

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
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
# Layer-5 Monomorphized `File` (`Int32` FDs)
# ===-----------------------------------------------------------------------===#


struct File(Movable):
    """Monomorphized async file handle supporting Layer 0 Senders & Layer 5 `Io`.
    """

    var fd: Int32
    var _closed: Bool

    def __init__(out self, fd: Int32):
        self.fd = fd
        self._closed = False

    def __init__(out self, *, deinit move: Self):
        self.fd = move.fd
        self._closed = move._closed

    @staticmethod
    def from_fd(fd: Int32) -> Self:
        return Self(fd)

    @staticmethod
    def open(
        path: String, flags: c_int, mode: c_int = 0o644
    ) raises IoError -> Self:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var raw_fd = open_file(path, flags, mode)
            if raw_fd < 0:
                raise IoError.from_errno(errno_val())
            return Self(Int32(raw_fd))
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
    ) raises IoError -> File:
        """Opens a file via `io` (supports both POSIX backends and `SimProactor` virtual FS).
        """
        return File(io.io_file_open(path, flags, mode))

    @staticmethod
    def open[
        I: Io
    ](mut io: I, path: String, opts: OpenOptions) raises IoError -> File:
        """Opens a file using `OpenOptions` via `io`."""
        return File(io.io_file_open(path, opts.to_posix_flags(), opts.mode))

    @staticmethod
    @inline(.always)
    def create[I: Io](mut io: I, path: String) raises IoError -> File:
        """Creates/truncates a read-write file via `io`."""
        return File.open(io, path, OpenOptions.read_write_create())

    @staticmethod
    @inline(.always)
    def open_read[I: Io](mut io: I, path: String) raises IoError -> File:
        """Opens an existing file read-only via `io`."""
        return File.open(io, path, OpenOptions.read_only())

    @staticmethod
    def open_async[
        I: Io
    ](
        mut io: I, path: String, flags: c_int, mode: c_int = 0o644
    ) raises IoError -> File:
        """Opens a file asynchronously (`io_uring` `OPENAT`, pool offload, or virtual FS in sim).
        """
        return File(io.io_openat(path, flags, mode))

    @staticmethod
    def open_async[
        I: Io
    ](
        mut io: I,
        path: String,
        opts: OpenOptions = OpenOptions.read_only(),
    ) raises IoError -> File:
        """Opens a file using `OpenOptions` asynchronously without blocking the reactor.
        """
        return File.open_async(io, path, opts.to_posix_flags(), opts.mode)

    @staticmethod
    def open_at[
        I: Io
    ](
        mut io: I,
        dirfd: Int32,
        rel_path: String,
        opts: OpenOptions = OpenOptions.read_only(),
    ) raises IoError -> File:
        """Opens `rel_path` asynchronously relative to directory descriptor `dirfd`.

        Supports `OpenOptions.with_no_follow()` (`O_NOFOLLOW`) and
        `with_directory()` (`O_DIRECTORY`) for TOCTOU-free directory traversal.
        """
        return File(
            io.io_openat(dirfd, rel_path, opts.to_posix_flags(), opts.mode)
        )

    @staticmethod
    def open_dir[
        I: Io
    ](mut io: I, path: String, no_follow: Bool = True) raises IoError -> File:
        """Opens directory `path` asynchronously with `O_DIRECTORY` (and `O_NOFOLLOW` by default).
        """
        var opts = (
            OpenOptions.read_only()
            .with_directory(True)
            .with_no_follow(no_follow)
        )
        return File.open_async(io, path, opts)

    @staticmethod
    def open_dir_at[
        I: Io
    ](
        mut io: I, dirfd: Int32, rel_path: String, no_follow: Bool = True
    ) raises IoError -> File:
        """Opens child directory `rel_path` relative to `dirfd` with `O_DIRECTORY` + `O_NOFOLLOW`.
        """
        var opts = (
            OpenOptions.read_only()
            .with_directory(True)
            .with_no_follow(no_follow)
        )
        return File.open_at(io, dirfd, rel_path, opts)

    @staticmethod
    def create_unique_at[
        I: Io
    ](
        mut io: I,
        dirfd: Int32,
        prefix: StringSpan = "perno_tmp_",
        mode: Int = 0o600,
        max_attempts: Int = 32,
    ) raises IoError -> Tuple[File, String]:
        """Atomically creates a unique temp file relative to `dirfd` (`O_CREAT | O_EXCL | O_NOFOLLOW`).

        Generates 128-bit random hex suffixes via `io.io_fill_random` (OS CSPRNG
        live, deterministic seeded PRNG under `SimProactor` DST) and retries
        only on `IoError.EXIST` up to `max_attempts`. Rejects prefixes
        containing `/` or NUL bytes with `IoError.INVAL`.
        """
        if max_attempts <= 0:
            raise IoError.INVAL
        var pbytes = prefix.as_bytes()
        for i in range(len(pbytes)):
            if pbytes[i] == UInt8(ord("/")) or pbytes[i] == UInt8(0):
                raise IoError.INVAL
        var opts = OpenOptions.create_new(mode)
        var rand_bytes = Array[UInt8, 16](fill=UInt8(0))
        comptime HEX = "0123456789abcdef"
        var hex_bytes = HEX.as_bytes()
        for _ in range(max_attempts):
            io.io_fill_random(Span(rand_bytes))
            var name_buf = List[UInt8](capacity=len(pbytes) + 32)
            for i in range(len(pbytes)):
                name_buf.append(pbytes[i])
            for i in range(16):
                var b = Int(rand_bytes[i])
                name_buf.append(hex_bytes[(b >> 4) & 0xF])
                name_buf.append(hex_bytes[b & 0xF])
            var rel_name = String(from_utf8_lossy=Span(name_buf))
            try:
                var f = File.open_at(io, dirfd, rel_name, opts)
                return (f^, rel_name^)
            except err:
                if err == IoError.EXIST:
                    continue
                raise err
        raise IoError.EXIST

    def read_at_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        offset: Int64,
        buf: MutPointer[UInt8, _],
        length: Int,
    ) -> FileReadAtSender[P]:
        var pp = Pointer(to=proactor).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        return FileReadAtSender[P](
            pp,
            self.fd,
            buf.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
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
    ) -> FileReadAtSender[P]:
        return self.read_at_sender(proactor, offset, buf.unsafe_ptr(), len(buf))

    @inline(.always)
    def read_at_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        offset: Int,
        buf: Span[mut=True, UInt8, _],
    ) -> FileReadAtSender[P]:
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
    ) -> FileWriteAtSender[P]:
        var pp = Pointer(to=proactor).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        return FileWriteAtSender[P](
            pp,
            self.fd,
            buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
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
    ) -> FileWriteAtSender[P]:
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
    ) -> FileWriteAtSender[P]:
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
    ) -> FileWriteAtSender[P]:
        return self.write_at_sender(proactor, offset, data.as_bytes())

    @inline(.always)
    def write_at_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        offset: Int,
        data: StringSpan,
    ) -> FileWriteAtSender[P]:
        return self.write_at_sender(proactor, Int64(offset), data.as_bytes())

    def fsync_sender[
        P: Proactor
    ](self, mut proactor: P, full_sync: Bool = True) -> FileSyncSender[P]:
        var pp = Pointer(to=proactor).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        return FileSyncSender[P](pp, self.fd, full_sync)

    @inline(.always)
    def closing[
        io_origin: MutOrigin, //, I: Io
    ](var self, ref[io_origin] io: I) -> ClosingFile[io_origin=io_origin, I=I]:
        """Moves this file into a linear `with` guard closing the FD on normal and `raise` exits.
        """
        var f = File(self.fd)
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
    ) raises IoError -> Int:
        var ptr = buf.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_file_read(self.fd, ptr, length, offset)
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
    ) raises IoError -> Int:
        return self.read_at(io, offset, buf.unsafe_ptr(), len(buf))

    @inline(.always)
    def read_at[
        I: Io
    ](
        mut self,
        mut io: I,
        offset: Int,
        buf: Span[mut=True, UInt8, _],
    ) raises IoError -> Int:
        return self.read_at(io, Int64(offset), buf.unsafe_ptr(), len(buf))

    def read_exact_at[
        I: Io
    ](
        mut self,
        mut io: I,
        offset: Int64,
        buf: Span[mut=True, UInt8, _],
    ) raises IoError:
        """Reads exactly `len(buf)` bytes starting at `offset`, looping over short reads.
        """
        var done = 0
        var total = len(buf)
        var base_ptr = buf.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        while done < total:
            var ptr = base_ptr.unsafe_offset(done)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            var n = io.io_file_read(
                self.fd, ptr, total - done, offset + Int64(done)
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
    ) raises IoError:
        self.read_exact_at(io, Int64(offset), buf)

    def write_at[
        I: Io
    ](
        mut self,
        mut io: I,
        offset: Int64,
        buf: ImmPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Int:
        var ptr = buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_file_write(self.fd, ptr, length, offset)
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
    ) raises IoError -> Int:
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
    ) raises IoError -> Int:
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
    ) raises IoError -> Int:
        return self.write_at(io, offset, data.as_bytes())

    @inline(.always)
    def write_at[
        I: Io
    ](
        mut self,
        mut io: I,
        offset: Int,
        data: StringSpan,
    ) raises IoError -> Int:
        return self.write_at(io, Int64(offset), data.as_bytes())

    def write_all_at[
        I: Io
    ](
        mut self,
        mut io: I,
        offset: Int64,
        data: Span[UInt8, _],
    ) raises IoError -> Int:
        """Writes all bytes of `data` starting at `offset`, looping over short writes.
        """
        var done = 0
        var total = len(data)
        var base_ptr = (
            data.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        while done < total:
            var ptr = base_ptr.unsafe_offset(done)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            var n = io.io_file_write(
                self.fd, ptr, total - done, offset + Int64(done)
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
    ) raises IoError -> Int:
        return self.write_all_at(io, Int64(offset), data)

    @inline(.always)
    def write_all_at[
        I: Io
    ](
        mut self,
        mut io: I,
        offset: Int64,
        data: StringSpan,
    ) raises IoError -> Int:
        return self.write_all_at(io, offset, data.as_bytes())

    @inline(.always)
    def write_all_at[
        I: Io
    ](
        mut self,
        mut io: I,
        offset: Int,
        data: StringSpan,
    ) raises IoError -> Int:
        return self.write_all_at(io, Int64(offset), data.as_bytes())

    def metadata[I: Io](self, mut io: I) raises IoError -> FileMetadata:
        """Returns file metadata asynchronously via `io.io_fstat(self.fd)` (live + `SimProactor`).
        """
        if self._closed:
            raise IoError.BADF
        return FileMetadata.from_proactor_stat(io.io_fstat(self.fd))

    @inline(.always)
    def size[I: Io](self, mut io: I) raises IoError -> Int64:
        """Returns file byte length asynchronously via `io.io_fstat(self.fd)`.
        """
        return self.metadata(io).size

    def set_len[I: Io](mut self, mut io: I, size: Int64) raises IoError:
        """Truncates or extends the file to `size` bytes via async `ftruncate`.
        """
        if self._closed:
            raise IoError.BADF
        if size < 0:
            raise IoError.INVAL
        io.io_ftruncate(self.fd, size)

    @inline(.always)
    def set_len[I: Io](mut self, mut io: I, size: Int) raises IoError:
        """Truncates or extends the file to `size` bytes via off-reactor `ftruncate`.
        """
        self.set_len(io, Int64(size))

    def read_to_end[
        I: Io
    ](mut self, mut io: I, mut out: List[UInt8]) raises IoError -> Int:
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
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            var n: Int
            try:
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](dst_ptr)
                n = io.io_file_read(self.fd, dst_ptr, chunk, offset)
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
    ](mut self, mut io: I, full_sync: Bool = True) raises IoError:
        io.io_fsync(self.fd, full_sync)

    def close[I: Io](deinit self, mut io: I) raises IoError:
        if not self._closed:
            io.io_close(self.fd)


struct FileHandle[origin: MutOrigin](TrivialRegisterPassable):
    """Zero-cost 8-byte `[]`-free forwarding view over a guarded `File` (`11.4`).

    Supports both `f.write_all_at(io, ...)` (zero `[]` derefs!) and legacy
    `f[].write_all_at(io, ...)` via `__getitem__` with identical register ABI.
    """

    var _ptr: MutPointer[File, Self.origin]

    @inline(.always)
    def __init__(out self, ptr: MutPointer[File, Self.origin]):
        self._ptr = ptr

    @inline(.always)
    def __getitem__(self) -> ref[Self.origin] File:
        return self._ptr[]

    @inline(.always)
    def fd(self) -> Int32:
        return self._ptr[].fd

    @inline(.always)
    def read_at_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        offset: Int64,
        buf: MutPointer[UInt8, _],
        length: Int,
    ) -> FileReadAtSender[P]:
        return self._ptr[].read_at_sender(proactor, offset, buf, length)

    @inline(.always)
    def read_at_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        offset: Int64,
        buf: Span[mut=True, UInt8, _],
    ) -> FileReadAtSender[P]:
        return self._ptr[].read_at_sender(proactor, offset, buf)

    @inline(.always)
    def read_at_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        offset: Int,
        buf: Span[mut=True, UInt8, _],
    ) -> FileReadAtSender[P]:
        return self._ptr[].read_at_sender(proactor, offset, buf)

    @inline(.always)
    def write_at_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        offset: Int64,
        buf: ImmPointer[UInt8, _],
        length: Int,
    ) -> FileWriteAtSender[P]:
        return self._ptr[].write_at_sender(proactor, offset, buf, length)

    @inline(.always)
    def write_at_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        offset: Int64,
        data: Span[UInt8, _],
    ) -> FileWriteAtSender[P]:
        return self._ptr[].write_at_sender(proactor, offset, data)

    @inline(.always)
    def write_at_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        offset: Int,
        data: Span[UInt8, _],
    ) -> FileWriteAtSender[P]:
        return self._ptr[].write_at_sender(proactor, offset, data)

    @inline(.always)
    def write_at_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        offset: Int64,
        data: StringSpan,
    ) -> FileWriteAtSender[P]:
        return self._ptr[].write_at_sender(proactor, offset, data)

    @inline(.always)
    def write_at_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        offset: Int,
        data: StringSpan,
    ) -> FileWriteAtSender[P]:
        return self._ptr[].write_at_sender(proactor, offset, data)

    @inline(.always)
    def fsync_sender[
        P: Proactor
    ](self, mut proactor: P, full_sync: Bool = True) -> FileSyncSender[P]:
        return self._ptr[].fsync_sender(proactor, full_sync)

    @inline(.always)
    def read_at[
        I: Io
    ](
        self,
        mut io: I,
        offset: Int64,
        buf: MutPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Int:
        return self._ptr[].read_at(io, offset, buf, length)

    @inline(.always)
    def read_at[
        I: Io
    ](
        self,
        mut io: I,
        offset: Int64,
        buf: Span[mut=True, UInt8, _],
    ) raises IoError -> Int:
        return self._ptr[].read_at(io, offset, buf)

    @inline(.always)
    def read_at[
        I: Io
    ](
        self,
        mut io: I,
        offset: Int,
        buf: Span[mut=True, UInt8, _],
    ) raises IoError -> Int:
        return self._ptr[].read_at(io, offset, buf)

    @inline(.always)
    def read_exact_at[
        I: Io
    ](
        self,
        mut io: I,
        offset: Int64,
        buf: Span[mut=True, UInt8, _],
    ) raises IoError:
        self._ptr[].read_exact_at(io, offset, buf)

    @inline(.always)
    def read_exact_at[
        I: Io
    ](
        self,
        mut io: I,
        offset: Int,
        buf: Span[mut=True, UInt8, _],
    ) raises IoError:
        self._ptr[].read_exact_at(io, offset, buf)

    @inline(.always)
    def write_at[
        I: Io
    ](
        self,
        mut io: I,
        offset: Int64,
        buf: ImmPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Int:
        return self._ptr[].write_at(io, offset, buf, length)

    @inline(.always)
    def write_at[
        I: Io
    ](
        self,
        mut io: I,
        offset: Int64,
        data: Span[UInt8, _],
    ) raises IoError -> Int:
        return self._ptr[].write_at(io, offset, data)

    @inline(.always)
    def write_at[
        I: Io
    ](
        self,
        mut io: I,
        offset: Int,
        data: Span[UInt8, _],
    ) raises IoError -> Int:
        return self._ptr[].write_at(io, offset, data)

    @inline(.always)
    def write_at[
        I: Io
    ](self, mut io: I, offset: Int64, data: StringSpan,) raises IoError -> Int:
        return self._ptr[].write_at(io, offset, data)

    @inline(.always)
    def write_at[
        I: Io
    ](self, mut io: I, offset: Int, data: StringSpan,) raises IoError -> Int:
        return self._ptr[].write_at(io, offset, data)

    @inline(.always)
    def write_all_at[
        I: Io
    ](
        self,
        mut io: I,
        offset: Int64,
        data: Span[UInt8, _],
    ) raises IoError -> Int:
        return self._ptr[].write_all_at(io, offset, data)

    @inline(.always)
    def write_all_at[
        I: Io
    ](
        self,
        mut io: I,
        offset: Int,
        data: Span[UInt8, _],
    ) raises IoError -> Int:
        return self._ptr[].write_all_at(io, offset, data)

    @inline(.always)
    def write_all_at[
        I: Io
    ](self, mut io: I, offset: Int64, data: StringSpan,) raises IoError -> Int:
        return self._ptr[].write_all_at(io, offset, data)

    @inline(.always)
    def write_all_at[
        I: Io
    ](self, mut io: I, offset: Int, data: StringSpan,) raises IoError -> Int:
        return self._ptr[].write_all_at(io, offset, data)

    @inline(.always)
    def metadata[I: Io](self, mut io: I) raises IoError -> FileMetadata:
        return self._ptr[].metadata(io)

    @inline(.always)
    def size[I: Io](self, mut io: I) raises IoError -> Int64:
        return self._ptr[].size(io)

    @inline(.always)
    def set_len[I: Io](self, mut io: I, size: Int64) raises IoError:
        self._ptr[].set_len(io, size)

    @inline(.always)
    def set_len[I: Io](self, mut io: I, size: Int) raises IoError:
        self._ptr[].set_len(io, size)

    @inline(.always)
    def read_to_end[
        I: Io
    ](self, mut io: I, mut out: List[UInt8]) raises IoError -> Int:
        return self._ptr[].read_to_end(io, out)

    @inline(.always)
    def sync_all[I: Io](self, mut io: I, full_sync: Bool = True) raises IoError:
        self._ptr[].sync_all(io, full_sync)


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

    var file: File
    var _io: MutPointer[Self.I, Self.io_origin]

    @inline(.always)
    def __init__(
        out self,
        var file: File,
        ref[Self.io_origin] io: Self.I,
    ):
        var f = File(file.fd)
        f._closed = file._closed
        self.file = f^
        self._io = Pointer(to=io)

    @inline(.always)
    def __enter__(
        mut self,
    ) -> FileHandle[origin_of(self.file)] __accesses(none Self.io_origin):
        return FileHandle[origin_of(self.file)](Pointer(to=self.file))

    @inline(.always)
    def __exit__(deinit self):
        if not self.file._closed:
            var fd = self.file.fd
            try:
                self._io[].io_close(fd)
            except:
                pass

    @inline(.always)
    def close(deinit self) raises IoError:
        """Explicitly consumes and closes this linear file handle."""
        if not self.file._closed:
            var fd = self.file.fd
            self._io[].io_close(fd)


struct _TempFileState(Movable):
    var file: File
    var dirfd: Int32
    var rel_name: String
    var persisted: Bool

    def __init__(out self, var file: File, dirfd: Int32, var rel_name: String):
        self.file = file^
        self.dirfd = dirfd
        self.rel_name = rel_name^
        self.persisted = False


struct TempFileHandle[origin: MutOrigin](Copyable, Movable):
    """Borrowed handle yielded by `with ClosingTempFile.create_at(...) as tmp:`.
    """

    var _ptr: MutPointer[_TempFileState, Self.origin]

    @inline(.always)
    def __init__(out self, ptr: MutPointer[_TempFileState, Self.origin]):
        self._ptr = ptr

    @inline(.always)
    def fd(self) -> Int32:
        return self._ptr[].file.fd

    @inline(.always)
    def dirfd(self) -> Int32:
        return self._ptr[].dirfd

    @inline(.always)
    def rel_name(self) -> String:
        return self._ptr[].rel_name

    @inline(.always)
    def mark_persisted(self):
        """Prevents automatic `remove_file_at` unlink on `with` exit (FD is still closed).
        """
        self._ptr[].persisted = True

    def take_parts(self) -> Tuple[File, String]:
        """Transfers `(File, rel_name)` ownership out of the `with` guard (no close/unlink on exit).
        """
        var f = File(self._ptr[].file.fd)
        f._closed = self._ptr[].file._closed
        self._ptr[].file.fd = Int32(-1)
        self._ptr[].file._closed = True
        self._ptr[].persisted = True
        var name = self._ptr[].rel_name
        return (f^, name^)

    @inline(.always)
    def read_at[
        I: Io
    ](
        self,
        mut io: I,
        offset: Int64,
        buf: Span[mut=True, UInt8, _],
    ) raises IoError -> Int:
        return self._ptr[].file.read_at(io, offset, buf)

    @inline(.always)
    def read_at[
        I: Io
    ](
        self,
        mut io: I,
        offset: Int,
        buf: Span[mut=True, UInt8, _],
    ) raises IoError -> Int:
        return self._ptr[].file.read_at(io, offset, buf)

    @inline(.always)
    def read_exact_at[
        I: Io
    ](
        self,
        mut io: I,
        offset: Int64,
        buf: Span[mut=True, UInt8, _],
    ) raises IoError:
        self._ptr[].file.read_exact_at(io, offset, buf)

    @inline(.always)
    def write_at[
        I: Io
    ](
        self,
        mut io: I,
        offset: Int64,
        data: Span[UInt8, _],
    ) raises IoError -> Int:
        return self._ptr[].file.write_at(io, offset, data)

    @inline(.always)
    def write_at[
        I: Io
    ](
        self,
        mut io: I,
        offset: Int,
        data: Span[UInt8, _],
    ) raises IoError -> Int:
        return self._ptr[].file.write_at(io, offset, data)

    @inline(.always)
    def write_all_at[
        I: Io
    ](
        self,
        mut io: I,
        offset: Int64,
        data: Span[UInt8, _],
    ) raises IoError -> Int:
        return self._ptr[].file.write_all_at(io, offset, data)

    @inline(.always)
    def write_all_at[
        I: Io
    ](
        self,
        mut io: I,
        offset: Int,
        data: Span[UInt8, _],
    ) raises IoError -> Int:
        return self._ptr[].file.write_all_at(io, offset, data)

    @inline(.always)
    def write_all_at[
        I: Io
    ](self, mut io: I, offset: Int, data: StringSpan) raises IoError -> Int:
        return self._ptr[].file.write_all_at(io, offset, data)

    @inline(.always)
    def metadata[I: Io](self, mut io: I) raises IoError -> FileMetadata:
        return self._ptr[].file.metadata(io)

    @inline(.always)
    def size[I: Io](self, mut io: I) raises IoError -> Int64:
        return self._ptr[].file.size(io)

    @inline(.always)
    def set_len[I: Io](self, mut io: I, size: Int64) raises IoError:
        self._ptr[].file.set_len(io, size)

    @inline(.always)
    def read_to_end[
        I: Io
    ](self, mut io: I, mut out: List[UInt8]) raises IoError -> Int:
        return self._ptr[].file.read_to_end(io, out)

    @inline(.always)
    def sync_all[I: Io](self, mut io: I, full_sync: Bool = True) raises IoError:
        self._ptr[].file.sync_all(io, full_sync)


struct ClosingTempFile[io_origin: MutOrigin, //, I: Io](
    not Deinitable else (
        "ClosingTempFile must be consumed via a `with` statement, `cleanup()`,"
        " `persist()`, or `into_parts()` so the temp FD is closed and unlinked"
        " on normal and `raise` exits"
    ),
    Movable,
):
    """Linear, origin-tracked RAII temp-file guard closing FD and unlinking via `remove_file_at`.
    """

    var _state: _TempFileState
    var _io: MutPointer[Self.I, Self.io_origin]

    @inline(.always)
    def __init__(
        out self,
        var file: File,
        dirfd: Int32,
        var rel_name: String,
        ref[Self.io_origin] io: Self.I,
    ):
        self._state = _TempFileState(file^, dirfd, rel_name^)
        self._io = Pointer(to=io)

    @staticmethod
    def create_at(
        ref[Self.io_origin] io: Self.I,
        dirfd: Int32,
        prefix: StringSpan = "perno_tmp_",
        mode: Int = 0o600,
        max_attempts: Int = 32,
    ) raises IoError -> Self:
        """Creates a unique temp file relative to `dirfd` wrapped in a linear `ClosingTempFile`.
        """
        var f, rel_name = File.create_unique_at(
            io, dirfd, prefix, mode, max_attempts
        )
        return Self(f^, dirfd, rel_name^, io)

    @inline(.always)
    def fd(self) -> Int32:
        return self._state.file.fd

    @inline(.always)
    def rel_name(self) -> String:
        return self._state.rel_name

    @inline(.always)
    def write_all_at(
        mut self, offset: Int, data: Span[UInt8, _]
    ) raises IoError -> Int:
        return self._state.file.write_all_at(self._io[], offset, data)

    @inline(.always)
    def write_all_at(
        mut self, offset: Int, data: StringSpan
    ) raises IoError -> Int:
        return self._state.file.write_all_at(self._io[], offset, data)

    @inline(.always)
    def read_at(
        mut self, offset: Int, buf: Span[mut=True, UInt8, _]
    ) raises IoError -> Int:
        return self._state.file.read_at(self._io[], offset, buf)

    @inline(.always)
    def __enter__(
        mut self,
    ) -> TempFileHandle[origin_of(self._state)] __accesses(none Self.io_origin):
        return TempFileHandle[origin_of(self._state)](Pointer(to=self._state))

    @inline(.always)
    def __exit__(deinit self):
        if not self._state.file._closed:
            var fd = self._state.file.fd
            try:
                self._io[].io_close(fd)
            except:
                pass
        if not self._state.persisted:
            try:
                self._io[].io_unlinkat(
                    self._state.dirfd, self._state.rel_name, is_dir=False
                )
            except:
                pass

    def persist(deinit self) raises IoError -> String:
        """Consumes the guard, closes the FD, keeps the file on disk, and returns `rel_name`.
        """
        if not self._state.file._closed:
            var fd = self._state.file.fd
            self._io[].io_close(fd)
        return self._state.rel_name

    def into_parts(deinit self) -> Tuple[File, String]:
        """Consumes the guard without closing or unlinking, transferring `(File, rel_name)`.
        """
        var f = File(self._state.file.fd)
        f._closed = self._state.file._closed
        var name = self._state.rel_name
        return (f^, name^)

    def cleanup(deinit self) raises IoError:
        """Explicitly consumes the guard, closing the FD and unlinking via `remove_file_at`.
        """
        var close_err = Optional[IoError](None)
        if not self._state.file._closed:
            var fd = self._state.file.fd
            try:
                self._io[].io_close(fd)
            except err:
                close_err = Optional(err)
        if not self._state.persisted:
            self._io[].io_unlinkat(
                self._state.dirfd, self._state.rel_name, is_dir=False
            )
        if case .some(err) = close_err:
            raise err


# ===-----------------------------------------------------------------------===#
# Async Path Operations & Zero-Copy `sendfile_to`
# ===-----------------------------------------------------------------------===#


def metadata[I: Io](mut io: I, path: String) raises IoError -> FileMetadata:
    """Queries filesystem metadata for `path` (following symlinks) asynchronously.
    """
    return FileMetadata.from_proactor_stat(
        io.io_statx(path, follow_symlinks=True)
    )


def symlink_metadata[
    I: Io
](mut io: I, path: String) raises IoError -> FileMetadata:
    """Queries filesystem metadata for `path` without following symlinks (`statx`/`lstat`).
    """
    return FileMetadata.from_proactor_stat(
        io.io_statx(path, follow_symlinks=False)
    )


def create_dir[
    I: Io
](mut io: I, path: String, mode: Int = 0o755) raises IoError:
    """Creates a directory at `path` with permissions `mode` asynchronously."""
    io.io_mkdirat(path, c_int(mode))


@inline(.always)
def create_dir[I: Io](mut io: I, path: String, mode: c_int) raises IoError:
    """Creates a directory at `path` with permissions `mode` asynchronously."""
    create_dir(io, path, Int(mode))


def remove_dir[I: Io](mut io: I, path: String) raises IoError:
    """Removes an empty directory at `path` asynchronously."""
    io.io_unlinkat(path, is_dir=True)


def remove_file[I: Io](mut io: I, path: String) raises IoError:
    """Unlinks a file or symlink at `path` asynchronously."""
    io.io_unlinkat(path, is_dir=False)


def remove_file_at[
    I: Io
](mut io: I, dirfd: Int32, rel_path: String) raises IoError:
    """Unlinks a file or symlink `rel_path` relative to `dirfd` asynchronously (TOCTOU-free).
    """
    io.io_unlinkat(dirfd, rel_path, is_dir=False)


def remove_dir_at[
    I: Io
](mut io: I, dirfd: Int32, rel_path: String) raises IoError:
    """Removes an empty directory `rel_path` relative to `dirfd` asynchronously.
    """
    io.io_unlinkat(dirfd, rel_path, is_dir=True)


def rename[I: Io](mut io: I, src: String, dst: String) raises IoError:
    """Atomically renames `src` to `dst` asynchronously."""
    io.io_renameat(src, dst)


def read_dir[I: Io](mut io: I, path: String) raises IoError -> List[String]:
    """Lists entry names in directory `path` off-reactor (skipping `.` and `..`).
    """
    return io.io_read_dir(path)


comptime _ENOTSOCK_ERR = IoError(
    Int32(-38 if CompilationTarget.is_macos() else -88)
)
comptime _ESPIPE_ERR = IoError(-29)
comptime _EOPNOTSUPP_DARWIN_ERR = IoError(-102)


def canonicalize[I: Io](mut io: I, path: String) raises IoError -> String:
    """Resolves a canonical filesystem path without stalling the reactor thread.

    - Live backends: offloads POSIX `realpath` onto `io.io_blocking`.
    - `SimProactor` DST: deterministically resolves `.`, `..`, and virtual symlinks.
    """
    return io.io_canonicalize(path)


def _remaining_timeout[
    I: Io
](mut io: I, deadline_ns: Optional[UInt64]) raises IoError -> Optional[
    Duration
]:
    if case .some(dl) = deadline_ns:
        var now = io.io_now_ns()
        if now >= dl:
            raise IoError.TIMED_OUT
        return Optional(Duration.ns(dl - now))
    return None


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
    file_fd: Int32,
    out_fd: Int32,
    offset: Int64,
    count: Int,
    deadline_ns: Optional[UInt64] = None,
    stop_token: StopToken = StopToken(),
) raises IoError -> Int:
    """Heap-buffered `read_at` + `io_send_with` fallback for `sendfile_to`."""
    if count <= 0:
        return 0
    if stop_token.stop_requested():
        raise IoError.STOPPED
    comptime BOUNCE_CAP: Int = 32768
    var cap = count if count < BOUNCE_CAP else BOUNCE_CAP
    var buf = List[UInt8]()
    buf.resize(cap, UInt8(0))
    var ptr = buf.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var sent = 0
    while sent < count:
        if stop_token.stop_requested():
            _ = buf
            raise IoError.STOPPED
        _ = _remaining_timeout(io, deadline_ns)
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
            if stop_token.stop_requested():
                _ = buf
                raise IoError.STOPPED
            var rem_tmo = _remaining_timeout(io, deadline_ns)
            var send_ptr = (
                ptr.unsafe_offset(off)
                .unsafe_mut_cast[False]()
                .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
            )
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](send_ptr)
            var w = io.io_send_with(
                out_fd, send_ptr, n - off, rem_tmo, stop_token
            )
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
    file: File,
    out_fd: Int32,
    offset: Int64,
    count: Int,
    timeout: Optional[Duration] = None,
    stop_token: StopToken = StopToken(),
) raises IoError -> Int:
    """Zero-copy transfers up to `count` bytes from `file` at `offset` to `out_fd`.

    Loops partial transfers and awaits event-driven write readiness
    (`io.io_poll_writable`, zero sleep polling) on `EAGAIN`, honoring optional
    `timeout` and cooperative `stop_token`. Falls back to `read_at` +
    `io_send_with` under `SimProactor` or when the OS rejects `sendfile`.
    """
    if file._closed:
        raise IoError.BADF
    if offset < 0 or count < 0:
        raise IoError.INVAL
    if stop_token.stop_requested():
        raise IoError.STOPPED
    if count == 0:
        return 0
    var deadline_ns: Optional[UInt64] = None
    if case .some(dur) = timeout:
        deadline_ns = Optional(io.io_now_ns() + dur.as_ns())
    if io.io_is_simulated():
        return _sendfile_bounce(
            io, file.fd, out_fd, offset, count, deadline_ns, stop_token
        )
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var in_fd = c_int(file.fd)
        var dst_fd = c_int(out_fd)
        var total_sent = 0
        var cur_off = offset
        while total_sent < count:
            if stop_token.stop_requested():
                raise IoError.STOPPED
            var rem_tmo = _remaining_timeout(io, deadline_ns)
            var rc = posix_sendfile(dst_fd, in_fd, cur_off, count - total_sent)
            if rc > 0:
                total_sent += rc
                cur_off += Int64(rc)
                continue
            if rc == 0:
                break
            var err = IoError(Int32(rc))
            if err == IoError.INTR:
                continue
            if err.is_would_block():
                if not io.supports_concurrency():
                    return total_sent + _sendfile_bounce(
                        io,
                        file.fd,
                        out_fd,
                        cur_off,
                        count - total_sent,
                        deadline_ns,
                        stop_token,
                    )
                io.io_poll_writable(out_fd, rem_tmo, stop_token)
                continue
            if _is_sendfile_unsupported(err):
                return total_sent + _sendfile_bounce(
                    io,
                    file.fd,
                    out_fd,
                    cur_off,
                    count - total_sent,
                    deadline_ns,
                    stop_token,
                )
            raise err
        return total_sent
    else:
        return _sendfile_bounce(
            io, file.fd, out_fd, offset, count, deadline_ns, stop_token
        )


@inline(.always)
def sendfile_to[
    I: Io
](
    mut io: I,
    file: File,
    out_fd: Int32,
    offset: Int,
    count: Int,
    timeout: Optional[Duration] = None,
    stop_token: StopToken = StopToken(),
) raises IoError -> Int:
    """Zero-copy transfers up to `count` bytes from `file` at `offset` to `out_fd`.
    """
    return sendfile_to(
        io, file, out_fd, Int64(offset), count, timeout, stop_token
    )
