"""Platform-normalized negative `IoError` codes for macOS and Linux."""

from std.sys import CompilationTarget

from perno.core.markers import Send, Sync


@fieldwise_init
struct IoError(Equatable, Send, Sync, TrivialRegisterPassable, Writable):
    """Compact negative error code normalizing POSIX/Darwin/Linux errors.

    Non-negative codes represent success (`OK = 0`), negative codes between
    `-999` and `-1` represent platform-matched `-errno` codes, and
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
    comptime NOTDIR = Self(-20)
    comptime ISDIR = Self(-21)
    comptime INVAL = Self(-22)
    comptime NFILE = Self(-23)
    comptime MFILE = Self(-24)
    comptime PIPE = Self(-32)
    comptime LOOP = Self(Int32(-62 if CompilationTarget.is_macos() else -40))

    comptime AGAIN = Self(Int32(-35 if CompilationTarget.is_macos() else -11))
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
        Int32(-60 if CompilationTarget.is_macos() else -110)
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
        Int32(-89 if CompilationTarget.is_macos() else -125)
    )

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
    def is_ok(self) -> Bool:
        return self.code >= 0

    @inline(.always)
    def is_would_block(self) -> Bool:
        return self == Self.AGAIN

    @inline(.always)
    def is_canceled(self) -> Bool:
        return self == Self.CANCELED

    @inline(.always)
    def is_timed_out(self) -> Bool:
        return self == Self.TIMED_OUT

    @inline(.always)
    def is_nobufs(self) -> Bool:
        return self == Self.NO_BUFS

    @inline(.always)
    def is_transient_accept_error(self) -> Bool:
        """Returns `True` for transient `accept()` errors that must not abort an accept loop.
        """
        return (
            self == Self.AGAIN
            or self == Self.INTR
            or self == Self.CONNABORTED
            or self == Self.CONNRESET
            or self == Self.MFILE
            or self == Self.NFILE
            or self == Self.NO_BUFS
            or self == Self.NOMEM
        )

    @inline(.always)
    def is_transient(self) -> Bool:
        """Returns `True` for temporary resource, scheduling, or network-blip errors.
        """
        return (
            self == Self.AGAIN
            or self == Self.INTR
            or self == Self.NO_BUFS
            or self == Self.NOMEM
            or self == Self.TIMED_OUT
            or self == Self.MFILE
            or self == Self.NFILE
            or self == Self.RING_FULL
            or self == Self.CONNABORTED
            or self == Self.CONNRESET
            or self == Self.NETRESET
        )

    @inline(.always)
    def is_retryable(self) -> Bool:
        """Returns `True` for errors generally safe for a retry policy (excludes `STOPPED`/`CANCELED`/`INVAL`/`EOF`).
        """
        return self.is_transient() or self == Self.CONNREFUSED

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
            case == Self.NOTDIR.code:
                writer.write("IoError(ENOTDIR)")
            case == Self.ISDIR.code:
                writer.write("IoError(EISDIR)")
            case == Self.LOOP.code:
                writer.write("IoError(ELOOP)")
            case == Self.AGAIN.code:
                writer.write("IoError(EAGAIN)")
            case == Self.INVAL.code:
                writer.write("IoError(EINVAL)")
            case == Self.NFILE.code:
                writer.write("IoError(ENFILE)")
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

    @inline(.never)
    def with_context(
        self,
        op: StaticString,
        fd: Int32 = -1,
        shard_id: Int32 = -1,
        var detail: String = String(),
    ) -> IoErrorContext:
        """Attaches cold-path structured context (`op`, `fd`, `shard_id`, `detail`).

        Marked `@inline(.never)` so the context construction (and its `String`
        allocation) never bloats or slows Layer-0 hot paths.
        """
        return IoErrorContext(self, op, fd, shard_id, detail^)


struct IoErrorContext(Copyable, Movable, Writable):
    """Option B cold-path structured error context wrapping a 4-byte `IoError`.

    Layer-0 APIs keep raising the compact `IoError`; applications and Option B
    layers that want rich diagnostics wrap failures at the boundary:

    ```mojo
    try:
        fd = io.io_accept(lfd)
    except e:
        raise e.with_context("accept", fd=lfd).to_error()
    ```

    Renders as `accept(fd=5, shard=0): IoError(EMFILE) [detail]`.
    """

    var err: IoError
    """The underlying compact error code."""
    var op: StaticString
    """The failing operation name (e.g. `"bind"`, `"connect"`, `"accept"`)."""
    var fd: Int32
    """The file descriptor involved, or `-1` when not applicable."""
    var shard_id: Int32
    """The owning shard id, or `-1` when unknown."""
    var detail: String
    """Optional free-form detail (address, path, parse position, ...)."""

    @inline(.never)
    def __init__(
        out self,
        err: IoError,
        op: StaticString,
        fd: Int32 = -1,
        shard_id: Int32 = -1,
        var detail: String = String(),
    ):
        self.err = err
        self.op = op
        self.fd = fd
        self.shard_id = shard_id
        self.detail = detail^

    @inline(.always)
    def is_transient(self) -> Bool:
        return self.err.is_transient()

    @inline(.always)
    def is_retryable(self) -> Bool:
        return self.err.is_retryable()

    @inline(.never)
    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.op, "(")
        var need_sep = False
        if self.fd >= 0:
            writer.write("fd=", self.fd)
            need_sep = True
        if self.shard_id >= 0:
            if need_sep:
                writer.write(", ")
            writer.write("shard=", self.shard_id)
        writer.write("): ", self.err)
        if self.detail:
            writer.write(" [", self.detail, "]")

    @inline(.never)
    def to_error(self) -> Error:
        return Error(String(self))
