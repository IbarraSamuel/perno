"""Layer 5 monomorphized async `File[Fd]` API (`open`, `OpenOptions`, `read_at`, `write_at`, `sync_all`)."""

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

from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    WorkerHandle,
)
from perno.core.traits import OperationState, Receiver, Sender
from perno.io.tcp import _int32_to_fd
from perno.io.traits import Io
from perno.proactor.traits import Proactor
from perno.sys.posix import errno_val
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
    var _pin: Optional[MutOpaquePointer[MutUntrackedOrigin]]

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
        self._pin = None

    def start(mut self, mut worker: WorkerHandle):
        self._pin = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var hdr_ptr = Pointer(to=self.header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self.proactor[].submit_file_read(
            hdr_ptr, self.fd, self.buf, self.length, self.offset, worker
        )

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var self_ptr = op.unsafe_bitcast[Self]()
        self_ptr[].header.res = res
        self_ptr[].header.flags = flags
        self_ptr[].header.state = OpStateCode.DONE
        if self_ptr[].has_recv:
            self_ptr[].has_recv = False
            var r = self_ptr[].recv.unsafe_ptr().unsafe_take_pointee()
            if res < 0:
                r^.set_error(worker, IoError(res))
            else:
                r^.set_value(worker, Int(res))

    def __deinit__(deinit self):
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct FileReadAtSender[P: Proactor](Sender):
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
    var _pin: Optional[MutOpaquePointer[MutUntrackedOrigin]]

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
        self._pin = None

    def start(mut self, mut worker: WorkerHandle):
        self._pin = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var hdr_ptr = Pointer(to=self.header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self.proactor[].submit_file_write(
            hdr_ptr, self.fd, self.buf, self.length, self.offset, worker
        )

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var self_ptr = op.unsafe_bitcast[Self]()
        self_ptr[].header.res = res
        self_ptr[].header.flags = flags
        self_ptr[].header.state = OpStateCode.DONE
        if self_ptr[].has_recv:
            self_ptr[].has_recv = False
            var r = self_ptr[].recv.unsafe_ptr().unsafe_take_pointee()
            if res < 0:
                r^.set_error(worker, IoError(res))
            else:
                r^.set_value(worker, Int(res))

    def __deinit__(deinit self):
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct FileWriteAtSender[P: Proactor](Sender):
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
    var _pin: Optional[MutOpaquePointer[MutUntrackedOrigin]]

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
        self._pin = None

    def start(mut self, mut worker: WorkerHandle):
        self._pin = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var hdr_ptr = Pointer(to=self.header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self.proactor[].submit_fsync(hdr_ptr, self.fd, self.full_sync, worker)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var self_ptr = op.unsafe_bitcast[Self]()
        self_ptr[].header.res = res
        self_ptr[].header.flags = flags
        self_ptr[].header.state = OpStateCode.DONE
        if self_ptr[].has_recv:
            self_ptr[].has_recv = False
            var r = self_ptr[].recv.unsafe_ptr().unsafe_take_pointee()
            if res < 0:
                r^.set_error(worker, IoError(res))
            else:
                r^.set_value(worker, None)

    def __deinit__(deinit self):
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct FileSyncSender[P: Proactor](Sender):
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
