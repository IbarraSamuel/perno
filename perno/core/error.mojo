"""Platform-normalized negative `IoError` codes for macOS, Linux, and Windows."""

from std.sys import CompilationTarget


@fieldwise_init
struct IoError(Equatable, TrivialRegisterPassable, Writable):
    """Compact negative error code normalizing POSIX/Darwin/Linux/Win32 errors.

    Non-negative codes represent success (`OK = 0`), negative codes between
    `-999` and `-1` represent platform-matched `-errno` / Win32 codes, and
    codes `<= -1000` represent Perno synthetic status/policy errors.
    """

    var code: Int32

    comptime OK = Self(0)
    comptime PERM = Self(-1)
    comptime NOENT = Self(-2)
    comptime INTR = Self(-4)
    comptime IO = Self(-5)
    comptime BADF = Self(-9)
    comptime NOMEM = Self(-12)
    comptime ACCES = Self(-13)
    comptime FAULT = Self(-14)
    comptime EXIST = Self(-17)
    comptime INVAL = Self(-22)
    comptime MFILE = Self(-24)
    comptime PIPE = Self(-32)

    comptime AGAIN = Self(
        Int32(
            -10035 if CompilationTarget._os()
            == "windows" else (-35 if CompilationTarget.is_macos() else -11)
        )
    )
    comptime WOULDBLOCK = Self.AGAIN
    comptime NOSYS = Self(Int32(-78 if CompilationTarget.is_macos() else -38))
    comptime OPNOTSUPP = Self(
        Int32(-45 if CompilationTarget.is_macos() else -95)
    )
    comptime ADDRINUSE = Self(
        Int32(-48 if CompilationTarget.is_macos() else -98)
    )
    comptime ADDRNOTAVAIL = Self(
        Int32(-49 if CompilationTarget.is_macos() else -99)
    )
    comptime NETRESET = Self(
        Int32(-52 if CompilationTarget.is_macos() else -102)
    )
    comptime CONNABORTED = Self(
        Int32(-53 if CompilationTarget.is_macos() else -103)
    )
    comptime CONNRESET = Self(
        Int32(-54 if CompilationTarget.is_macos() else -104)
    )
    comptime NO_BUFS = Self(
        Int32(-55 if CompilationTarget.is_macos() else -105)
    )
    comptime NOBUFS = Self.NO_BUFS
    comptime ISCONN = Self(Int32(-56 if CompilationTarget.is_macos() else -106))
    comptime NOTCONN = Self(
        Int32(-57 if CompilationTarget.is_macos() else -107)
    )
    comptime TIMED_OUT = Self(
        Int32(
            -258 if CompilationTarget._os()
            == "windows" else (-60 if CompilationTarget.is_macos() else -110)
        )
    )
    comptime CONNREFUSED = Self(
        Int32(-61 if CompilationTarget.is_macos() else -111)
    )
    comptime ALREADY = Self(
        Int32(-37 if CompilationTarget.is_macos() else -114)
    )
    comptime INPROGRESS = Self(
        Int32(-36 if CompilationTarget.is_macos() else -115)
    )
    comptime CANCELED = Self(
        Int32(
            -995 if CompilationTarget._os()
            == "windows" else (-89 if CompilationTarget.is_macos() else -125)
        )
    )
    comptime WIN_IO_PENDING = Self(-997)

    # Perno synthetic negative error codes (<= -1000)
    comptime CONCURRENCY_UNAVAILABLE = Self(-1000)
    comptime EPOLL_FALLBACK_REQUIRED = Self(-1001)
    comptime RING_FULL = Self(-1002)
    comptime NOT_SUPPORTED = Self(-1003)
    comptime EOF = Self(-1004)
    comptime STOPPED = Self(-1005)
    comptime KERNEL_TOO_OLD = Self(-1006)

    @inline(.always)
    @staticmethod
    def from_errno(errno: Int32) -> Self:
        """Converts a positive or negative POSIX/Darwin/Linux errno into `IoError`.
        """
        if errno > 0:
            return Self(-errno)
        return Self(errno)

    @inline(.always)
    @staticmethod
    def from_win32_error(err: UInt32) -> Self:
        """Normalizes a Win32 / Winsock `GetLastError()` code into `IoError`."""
        match err:
            case 0:
                return Self.OK
            case 997:  # ERROR_IO_PENDING / WSA_IO_PENDING
                return Self.WIN_IO_PENDING
            case 995:  # ERROR_OPERATION_ABORTED
                return Self.CANCELED
            case 258:  # WAIT_TIMEOUT
                return Self.TIMED_OUT
            case 10035:  # WSAEWOULDBLOCK
                return Self.AGAIN
            case 10036:  # WSAEINPROGRESS
                return Self.INPROGRESS
            case 10054:  # WSAECONNRESET
                return Self.CONNRESET
            case 10055:  # WSAENOBUFS
                return Self.NO_BUFS
            case 10060:  # WSAETIMEDOUT
                return Self.TIMED_OUT
            case 10061:  # WSAECONNREFUSED
                return Self.CONNREFUSED
            case 5:  # ERROR_ACCESS_DENIED
                return Self.ACCES
            case 6:  # ERROR_INVALID_HANDLE
                return Self.BADF
            case 87:  # ERROR_INVALID_PARAMETER
                return Self.INVAL
            case _:
                return Self(-Int32(err))

    @inline(.always)
    @staticmethod
    def from_win32(err: UInt32) -> Self:
        """Alias for `from_win32_error`."""
        return Self.from_win32_error(err)

    @inline(.always)
    def is_ok(self) -> Bool:
        return self.code >= 0

    @inline(.always)
    def is_would_block(self) -> Bool:
        return self == Self.AGAIN or self == Self.WIN_IO_PENDING

    @inline(.always)
    def is_canceled(self) -> Bool:
        return self == Self.CANCELED

    @inline(.always)
    def is_timed_out(self) -> Bool:
        return self == Self.TIMED_OUT

    @inline(.always)
    def is_nobufs(self) -> Bool:
        return self == Self.NO_BUFS

    def write_to(self, mut writer: Some[Writer]):
        match self.code:
            case == Self.OK.code:
                writer.write("IoError(OK)")
            case == Self.PERM.code:
                writer.write("IoError(EPERM)")
            case == Self.NOENT.code:
                writer.write("IoError(ENOENT)")
            case == Self.INTR.code:
                writer.write("IoError(EINTR)")
            case == Self.IO.code:
                writer.write("IoError(EIO)")
            case == Self.BADF.code:
                writer.write("IoError(EBADF)")
            case == Self.NOMEM.code:
                writer.write("IoError(ENOMEM)")
            case == Self.ACCES.code:
                writer.write("IoError(EACCES)")
            case == Self.FAULT.code:
                writer.write("IoError(EFAULT)")
            case == Self.EXIST.code:
                writer.write("IoError(EEXIST)")
            case == Self.AGAIN.code:
                writer.write("IoError(EAGAIN)")
            case == Self.INVAL.code:
                writer.write("IoError(EINVAL)")
            case == Self.MFILE.code:
                writer.write("IoError(EMFILE)")
            case == Self.PIPE.code:
                writer.write("IoError(EPIPE)")
            case == Self.NOSYS.code:
                writer.write("IoError(ENOSYS)")
            case == Self.OPNOTSUPP.code:
                writer.write("IoError(EOPNOTSUPP)")
            case == Self.ADDRINUSE.code:
                writer.write("IoError(EADDRINUSE)")
            case == Self.ADDRNOTAVAIL.code:
                writer.write("IoError(EADDRNOTAVAIL)")
            case == Self.NETRESET.code:
                writer.write("IoError(ENETRESET)")
            case == Self.CONNABORTED.code:
                writer.write("IoError(ECONNABORTED)")
            case == Self.CONNRESET.code:
                writer.write("IoError(ECONNRESET)")
            case == Self.NO_BUFS.code:
                writer.write("IoError(ENOBUFS)")
            case == Self.ISCONN.code:
                writer.write("IoError(EISCONN)")
            case == Self.NOTCONN.code:
                writer.write("IoError(ENOTCONN)")
            case == Self.TIMED_OUT.code:
                writer.write("IoError(ETIMEDOUT)")
            case == Self.CONNREFUSED.code:
                writer.write("IoError(ECONNREFUSED)")
            case == Self.ALREADY.code:
                writer.write("IoError(EALREADY)")
            case == Self.INPROGRESS.code:
                writer.write("IoError(EINPROGRESS)")
            case == Self.CANCELED.code:
                writer.write("IoError(ECANCELED)")
            case == Self.WIN_IO_PENDING.code:
                writer.write("IoError(ERROR_IO_PENDING)")
            case == Self.CONCURRENCY_UNAVAILABLE.code:
                writer.write("IoError(CONCURRENCY_UNAVAILABLE)")
            case == Self.EPOLL_FALLBACK_REQUIRED.code:
                writer.write(
                    "IoError(EPOLL_FALLBACK_REQUIRED: io_uring_setup failed;"
                    " set config.allow_epoll_fallback=True or"
                    " PERNO_ALLOW_EPOLL_FALLBACK=1 to opt into epoll)"
                )
            case == Self.RING_FULL.code:
                writer.write("IoError(RING_FULL)")
            case == Self.NOT_SUPPORTED.code:
                writer.write("IoError(NOT_SUPPORTED)")
            case == Self.EOF.code:
                writer.write("IoError(EOF)")
            case == Self.STOPPED.code:
                writer.write("IoError(STOPPED)")
            case == Self.KERNEL_TOO_OLD.code:
                writer.write("IoError(KERNEL_TOO_OLD)")
            case _:
                writer.write("IoError(", self.code, ")")

    def to_error(self) -> Error:
        return Error(String(self))
