"""Layer 5 monomorphized async subprocess & pipe API (`Command`, `Child`, `AsyncPipe`, `Stdio`, `ExitStatus`) (gap `2.7`).

Built on POSIX `posix_spawnp` + non-blocking pipes integrated with Perno's
`Proactor` (`submit_pipe_read`/`submit_pipe_write`) and `AsyncRead`/`AsyncWrite`
byte-stream traits (zero TLS per `LD-5`).
"""

from std.collections import Array, List
from std.ffi import c_int, c_size_t, c_ssize_t, c_uint, external_call
from std.memory import (
    ImmOpaquePointer,
    ImmPointer,
    MutOpaquePointer,
    MutPointer,
    Pointer,
)
from std.sys import CompilationTarget, inlined_assembly

from perno.core.error import IoError
from perno.core.stop import StopToken
from perno.io.stream import AsyncRead, AsyncWrite
from perno.io.traits import Io
from perno.sys.posix import errno_val
from perno.sys.socket import (
    F_GETFL,
    F_SETFL,
    O_NONBLOCK,
    O_RDONLY,
    O_WRONLY,
    close as sys_close,
    fcntl,
    set_nonblocking,
)


comptime _STDIN_FILENO: c_int = 0
comptime _STDOUT_FILENO: c_int = 1
comptime _STDERR_FILENO: c_int = 2

comptime _F_SETFD: c_int = 2
comptime _FD_CLOEXEC: c_int = 1

comptime _WNOHANG: c_int = 1
comptime _SIGKILL: c_int = 9
comptime _SIGPIPE: c_int = 13
comptime _SIGTERM: c_int = 15

comptime _PROC_POLLIN: Int16 = 0x0001


@fieldwise_init
struct _ProcPollFd(Defaultable, TrivialRegisterPassable):
    var fd: c_int
    var events: Int16
    var revents: Int16

    def __init__(out self):
        self.fd = 0
        self.events = 0
        self.revents = 0


@inline(.always)
def _ignore_sigpipe_once():
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        _ = external_call["signal", UInt](_SIGPIPE, UInt(1))


@inline(.always)
def _set_cloexec(fd: c_int) -> c_int:
    return fcntl(fd, _F_SETFD, _FD_CLOEXEC)


@inline(.always)
def _posix_pipe(fds: MutPointer[c_int, MutUnsafeUntrackedOrigin]) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pipe", c_int](fds)
    else:
        return -1


@inline(.always)
def _posix_read_nb(fd: c_int, buf: MutOpaquePointer[_], length: Int) -> Int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return Int(external_call["read", c_ssize_t](fd, buf, c_size_t(length)))
    else:
        return -1


@inline(.always)
def _posix_waitpid(
    pid: c_int,
    status: MutPointer[c_int, MutUnsafeUntrackedOrigin],
    options: c_int,
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["waitpid", c_int](pid, status, options)
    else:
        return -1


@inline(.always)
def _posix_kill(pid: c_int, sig: c_int) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["kill", c_int](pid, sig)
    else:
        return -1


def _get_host_environ() -> Optional[ImmOpaquePointer[ImmUnsafeUntrackedOrigin]]:
    """Returns POSIX `char **environ` safely on Darwin (`_NSGetEnviron`) and Linux (`dlsym`).
    """
    comptime if CompilationTarget.is_macos():
        var envpp = external_call[
            "_NSGetEnviron",
            Optional[
                MutPointer[
                    Optional[ImmOpaquePointer[ImmUnsafeUntrackedOrigin]],
                    MutUnsafeUntrackedOrigin,
                ]
            ],
        ]()
        if case .some(p) = envpp:
            return p[]
        return None
    elif CompilationTarget.is_linux():
        var sym_name = String("environ\0")
        var sym = external_call[
            "dlsym",
            Optional[
                MutPointer[
                    Optional[ImmOpaquePointer[ImmUnsafeUntrackedOrigin]],
                    MutUnsafeUntrackedOrigin,
                ]
            ],
        ](
            Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]](),
            sym_name.unsafe_ptr(),
        )
        _ = sym_name
        if case .some(p) = sym:
            return p[]
        return None
    else:
        return None


def _poll_two_fds(fd0: c_int, fd1: c_int, timeout_ms: c_int) raises IoError:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var pfds: Array[_ProcPollFd, 2] = [
            _ProcPollFd(fd0, _PROC_POLLIN, Int16(0)),
            _ProcPollFd(fd1, _PROC_POLLIN, Int16(0)),
        ]
        var ptr = pfds.unsafe_ptr().unsafe_bitcast[NoneType]()
        var rc: c_int
        comptime if CompilationTarget.is_macos():
            rc = external_call["poll", c_int](ptr, c_uint(2), timeout_ms)
        else:
            rc = external_call["poll", c_int](ptr, c_size_t(2), timeout_ms)
        _ = pfds
        if rc < 0:
            var err = IoError.from_errno(errno_val())
            if err != IoError.INTR:
                raise err


def _close_if_open(mut fd: c_int):
    if fd >= 0:
        _ = sys_close(fd)
        fd = -1


# ===-----------------------------------------------------------------------===#
# `Stdio`, `ExitStatus`, `Output`
# ===-----------------------------------------------------------------------===#


enum Stdio(Equatable, TrivialRegisterPassable, Writable):
    """Child process standard I/O stream configuration."""

    case INHERIT
    case PIPED
    case NULL

    def write_to(self, mut writer: Some[Writer]):
        match self:
            case .INHERIT:
                writer.write("Stdio.INHERIT")
            case .PIPED:
                writer.write("Stdio.PIPED")
            case .NULL:
                writer.write("Stdio.NULL")


@fieldwise_init
struct ExitStatus(Defaultable, Equatable, TrivialRegisterPassable, Writable):
    """Decoded POSIX `waitpid` termination status of a child process."""

    var raw_status: Int32

    def __init__(out self):
        self.raw_status = 0

    @inline(.always)
    def exited(self) -> Bool:
        """Returns `True` if the child exited normally (`WIFEXITED`)."""
        return (self.raw_status & 0x7F) == 0

    @inline(.always)
    def signaled(self) -> Bool:
        """Returns `True` if the child was terminated by a signal (`WIFSIGNALED`).
        """
        var sig = self.raw_status & 0x7F
        return sig != 0 and sig != 0x7F

    @inline(.always)
    def code(self) -> Optional[Int32]:
        """Returns the exit status code (`0..255`) if exited normally, else `None`.
        """
        if self.exited():
            return (self.raw_status >> 8) & 0xFF
        return None

    @inline(.always)
    def signal(self) -> Optional[Int32]:
        """Returns the terminating signal number if killed by a signal, else `None`.
        """
        if self.signaled():
            return self.raw_status & 0x7F
        return None

    @inline(.always)
    def success(self) -> Bool:
        """Returns `True` iff the child exited normally with code `0`."""
        return self.exited() and ((self.raw_status >> 8) & 0xFF) == 0

    def write_to(self, mut writer: Some[Writer]):
        if case .some(c) = self.code():
            writer.write("ExitStatus(code=", c, ")")
        elif case .some(s) = self.signal():
            writer.write("ExitStatus(signal=", s, ")")
        else:
            writer.write("ExitStatus(raw=", self.raw_status, ")")


struct Output(Copyable, Movable):
    """Collected exit status and piped stdout/stderr bytes from a completed child.
    """

    var status: ExitStatus
    var stdout: List[UInt8]
    var stderr: List[UInt8]

    def __init__(
        out self,
        status: ExitStatus,
        var stdout: List[UInt8],
        var stderr: List[UInt8],
    ):
        self.status = status
        self.stdout = stdout^
        self.stderr = stderr^

    def stdout_string(self) -> String:
        """Decodes `stdout` bytes into a UTF-8 `String` (lossy on invalid bytes).
        """
        return String(from_utf8_lossy=Span(self.stdout))

    def stderr_string(self) -> String:
        """Decodes `stderr` bytes into a UTF-8 `String` (lossy on invalid bytes).
        """
        return String(from_utf8_lossy=Span(self.stderr))


# ===-----------------------------------------------------------------------===#
# `AsyncPipe`, `PipeHandle`, & Linear `ClosingPipe`
# ===-----------------------------------------------------------------------===#


struct AsyncPipe(AsyncRead, AsyncWrite, Movable):
    """Non-blocking proactor-backed POSIX pipe (`Int32` FDs) conforming to `AsyncRead` & `AsyncWrite`.
    """

    var fd: Int32
    var _closed: Bool
    var _owns_fd: Bool
    var _saved_flags: Optional[c_int]

    def __init__(out self, fd: Int32):
        self.fd = fd
        self._closed = False
        self._owns_fd = True
        self._saved_flags = None

    def __init__(out self, *, deinit move: Self):
        self.fd = move.fd
        self._closed = move._closed
        self._owns_fd = move._owns_fd
        self._saved_flags = move._saved_flags

    @staticmethod
    def from_fd(fd: Int32) -> Self:
        return Self(fd)

    @staticmethod
    def _borrow_stdio(raw_fd: c_int) raises IoError -> AsyncPipe:
        """Wraps a borrowed stdio FD (0/1/2) in `AsyncPipe`, preserving original `O_NONBLOCK` flags.
        """
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            _ignore_sigpipe_once()
            var orig_fl = fcntl(raw_fd, F_GETFL, 0)
            if orig_fl < 0:
                raise IoError.from_errno(errno_val())
            if (orig_fl & O_NONBLOCK) == 0:
                if fcntl(raw_fd, F_SETFL, orig_fl | O_NONBLOCK) < 0:
                    raise IoError.from_errno(errno_val())
            var p = AsyncPipe(Int32(raw_fd))
            p._owns_fd = False
            p._saved_flags = Optional(orig_fl)
            return p^
        else:
            raise IoError.NOT_SUPPORTED

    @staticmethod
    def pair[I: Io](mut io: I) raises IoError -> Tuple[AsyncPipe, AsyncPipe]:
        """Creates a non-blocking, `FD_CLOEXEC` `(reader, writer)` pipe pair."""
        if io.io_is_simulated():
            raise IoError.NOT_SUPPORTED
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            _ignore_sigpipe_once()
            var fds = Array[c_int, 2](fill=c_int(-1))
            var rc = _posix_pipe(
                fds.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            if rc != 0:
                raise IoError.from_errno(errno_val())
            var rfd = fds[0]
            var wfd = fds[1]
            _ = _set_cloexec(rfd)
            _ = _set_cloexec(wfd)
            if set_nonblocking(rfd) != 0 or set_nonblocking(wfd) != 0:
                var err = IoError.from_errno(errno_val())
                _ = sys_close(rfd)
                _ = sys_close(wfd)
                raise err
            return (AsyncPipe(Int32(rfd)), AsyncPipe(Int32(wfd)))
        else:
            raise IoError.NOT_SUPPORTED

    @inline(.always)
    def is_closed(self) -> Bool:
        return self._closed

    def read[
        I: Io
    ](mut self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError -> Int:
        if self._closed:
            raise IoError.BADF
        if len(buf) == 0:
            return 0
        return io.io_pipe_read(
            self.fd,
            buf.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            len(buf),
        )

    def write[
        I: Io
    ](mut self, mut io: I, data: Span[UInt8, _]) raises IoError -> Int:
        if self._closed:
            raise IoError.BADF
        if len(data) == 0:
            return 0
        return io.io_pipe_write(
            self.fd,
            data.unsafe_ptr().unsafe_mut_cast[False](),
            len(data),
        )

    def shutdown_write[I: Io](mut self, mut io: I) raises IoError:
        """Closes the pipe write end so the reader observes EOF."""
        self.close(io)

    def write_all[
        I: Io
    ](mut self, mut io: I, data: Span[UInt8, _]) raises IoError:
        """Writes all bytes in `data`, looping over short pipe writes."""
        var off = 0
        var total = len(data)
        while off < total:
            var n = self.write(io, data[off:])
            if n <= 0:
                raise IoError.PIPE
            off += n

    @inline(.always)
    def write_all[I: Io](mut self, mut io: I, data: StringSpan) raises IoError:
        self.write_all(io, data.as_bytes())

    def read_to_end[
        I: Io
    ](mut self, mut io: I, mut out: List[UInt8]) raises IoError -> Int:
        """Reads all bytes until EOF, appending to `out` and returning bytes added.
        """
        var chunk = List[UInt8]()
        chunk.resize(4096, UInt8(0))
        var total = 0
        while True:
            var n = self.read(io, Span(chunk))
            if n == 0:
                break
            for i in range(n):
                out.append(chunk[i])
            total += n
        return total

    def close[I: Io](mut self, mut io: I) raises IoError:
        """Closes owned pipe FDs through `io`, or restores original flags for borrowed stdio FDs.
        """
        if not self._closed:
            self._closed = True
            comptime if (
                CompilationTarget.is_macos() or CompilationTarget.is_linux()
            ):
                if case .some(orig_fl) = self._saved_flags:
                    _ = fcntl(c_int(self.fd), F_SETFL, orig_fl)
                    self._saved_flags = None
            if self._owns_fd:
                io.io_close(self.fd)

    @inline(.always)
    def closing[
        io_origin: MutOrigin, //, I: Io
    ](var self, ref[io_origin] io: I) -> ClosingPipe[io_origin=io_origin, I=I]:
        var p = AsyncPipe(self.fd)
        p._closed = self._closed
        p._owns_fd = self._owns_fd
        p._saved_flags = self._saved_flags
        return ClosingPipe[io_origin=io_origin, I=I](p^, io)


struct PipeHandle[origin: MutOrigin](TrivialRegisterPassable):
    """Zero-cost 8-byte `[]`-free forwarding view over a guarded `AsyncPipe` (`11.4`).

    Supports both `pipe.read(io, ...)` (zero `[]` derefs!) and legacy
    `pipe[].read(io, ...)` via `__getitem__` with identical register ABI.
    """

    var _ptr: MutPointer[AsyncPipe, Self.origin]

    @inline(.always)
    def __init__(out self, ptr: MutPointer[AsyncPipe, Self.origin]):
        self._ptr = ptr

    @inline(.always)
    def __getitem__(self) -> ref[Self.origin] AsyncPipe:
        return self._ptr[]

    @inline(.always)
    def fd(self) -> Int32:
        return self._ptr[].fd

    @inline(.always)
    def is_closed(self) -> Bool:
        return self._ptr[].is_closed()

    @inline(.always)
    def read[
        I: Io
    ](self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError -> Int:
        return self._ptr[].read(io, buf)

    @inline(.always)
    def write[
        I: Io
    ](self, mut io: I, data: Span[UInt8, _]) raises IoError -> Int:
        return self._ptr[].write(io, data)

    @inline(.always)
    def shutdown_write[I: Io](self, mut io: I) raises IoError:
        self._ptr[].shutdown_write(io)

    @inline(.always)
    def write_all[I: Io](self, mut io: I, data: Span[UInt8, _]) raises IoError:
        self._ptr[].write_all(io, data)

    @inline(.always)
    def write_all[I: Io](self, mut io: I, data: StringSpan) raises IoError:
        self._ptr[].write_all(io, data)

    @inline(.always)
    def read_to_end[
        I: Io
    ](self, mut io: I, mut out: List[UInt8]) raises IoError -> Int:
        return self._ptr[].read_to_end(io, out)


struct ClosingPipe[io_origin: MutOrigin, //, I: Io](
    not Deinitable else (
        "ClosingPipe must be consumed via a `with` statement (e.g. `with"
        " pipe^.closing(io) as p:` so the pipe FD is closed on normal and"
        " `raise` exits)"
    ),
    Movable,
):
    """Linear, origin-tracked `with` guard closing `AsyncPipe` on normal or `raise` exit.
    """

    var pipe: AsyncPipe
    var _io: MutPointer[Self.I, Self.io_origin]

    @inline(.always)
    def __init__(
        out self,
        var pipe: AsyncPipe,
        ref[Self.io_origin] io: Self.I,
    ):
        var p = AsyncPipe(pipe.fd)
        p._closed = pipe._closed
        p._owns_fd = pipe._owns_fd
        p._saved_flags = pipe._saved_flags
        self.pipe = p^
        self._io = Pointer(to=io)

    @inline(.always)
    def __enter__(
        mut self,
    ) -> PipeHandle[origin_of(self.pipe)] __accesses(none Self.io_origin):
        return PipeHandle[origin_of(self.pipe)](Pointer(to=self.pipe))

    @inline(.always)
    def __exit__(deinit self):
        if not self.pipe._closed:
            try:
                self.pipe.close(self._io[])
            except:
                pass

    @inline(.always)
    def close(deinit self) raises IoError:
        """Explicitly consumes and closes this linear pipe handle."""
        if not self.pipe._closed:
            self.pipe.close(self._io[])


def async_stdin() raises IoError -> AsyncPipe:
    """Wraps current-process `stdin` (FD 0) in an `AsyncPipe`, saving `O_NONBLOCK` flags to restore on `close()`.
    """
    return AsyncPipe._borrow_stdio(_STDIN_FILENO)


def async_stdout() raises IoError -> AsyncPipe:
    """Wraps current-process `stdout` (FD 1) in an `AsyncPipe`, saving `O_NONBLOCK` flags to restore on `close()`.
    """
    return AsyncPipe._borrow_stdio(_STDOUT_FILENO)


def async_stderr() raises IoError -> AsyncPipe:
    """Wraps current-process `stderr` (FD 2) in an `AsyncPipe`, saving `O_NONBLOCK` flags to restore on `close()`.
    """
    return AsyncPipe._borrow_stdio(_STDERR_FILENO)


# ===-----------------------------------------------------------------------===#
# `Child` & `Command`
# ===-----------------------------------------------------------------------===#


struct Child(Movable):
    """Handle to a spawned child process with optional non-blocking stdio pipes.
    """

    var pid: Int32
    var stdin: Optional[AsyncPipe]
    var stdout: Optional[AsyncPipe]
    var stderr: Optional[AsyncPipe]
    var _exited: Optional[ExitStatus]

    def __init__(
        out self,
        pid: Int32,
        var stdin: Optional[AsyncPipe] = None,
        var stdout: Optional[AsyncPipe] = None,
        var stderr: Optional[AsyncPipe] = None,
    ):
        self.pid = pid
        self.stdin = stdin^
        self.stdout = stdout^
        self.stderr = stderr^
        self._exited = None

    def __init__(out self, *, deinit move: Self):
        self.pid = move.pid
        self.stdin = move.stdin^
        self.stdout = move.stdout^
        self.stderr = move.stderr^
        self._exited = move._exited

    @inline(.always)
    def id(self) -> Int32:
        """Returns the OS process ID of the child."""
        return self.pid

    def take_stdin(mut self) -> Optional[AsyncPipe]:
        """Takes ownership of the child's stdin pipe (if `Stdio.PIPED`)."""
        if Bool(self.stdin):
            var p = self.stdin.unsafe_take()
            self.stdin = None
            return Optional(p^)
        return None

    def take_stdout(mut self) -> Optional[AsyncPipe]:
        """Takes ownership of the child's stdout pipe (if `Stdio.PIPED`)."""
        if Bool(self.stdout):
            var p = self.stdout.unsafe_take()
            self.stdout = None
            return Optional(p^)
        return None

    def take_stderr(mut self) -> Optional[AsyncPipe]:
        """Takes ownership of the child's stderr pipe (if `Stdio.PIPED`)."""
        if Bool(self.stderr):
            var p = self.stderr.unsafe_take()
            self.stderr = None
            return Optional(p^)
        return None

    def try_wait(mut self) raises IoError -> Optional[ExitStatus]:
        """Non-blocking check (`waitpid(WNOHANG)`); returns `ExitStatus` once reaped.
        """
        if case .some(st) = self._exited:
            return Optional(st)
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var status = c_int(0)
            while True:
                var rc = _posix_waitpid(
                    c_int(self.pid),
                    Pointer(to=status).unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ](),
                    _WNOHANG,
                )
                if rc == 0:
                    return None
                if rc > 0:
                    var es = ExitStatus(Int32(status))
                    self._exited = Optional(es)
                    return Optional(es)
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def kill(mut self, sig: Int32 = Int32(_SIGKILL)) raises IoError:
        """Sends `sig` (default `SIGKILL`) to the child if it has not yet been reaped.
        """
        if Bool(self._exited):
            return
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var rc = _posix_kill(c_int(self.pid), c_int(sig))
            if rc != 0:
                var err = IoError.from_errno(errno_val())
                # ESRCH (-3): child already exited before kill arrived.
                if err.code != Int32(-3):
                    raise err
        else:
            raise IoError.NOT_SUPPORTED

    def _reap_blocking(mut self) raises IoError -> ExitStatus:
        if case .some(st) = self._exited:
            return st
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var status = c_int(0)
            while True:
                var rc = _posix_waitpid(
                    c_int(self.pid),
                    Pointer(to=status).unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ](),
                    c_int(0),
                )
                if rc > 0:
                    var es = ExitStatus(Int32(status))
                    self._exited = Optional(es)
                    return es
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def close_pipes[I: Io](mut self, mut io: I):
        """Best-effort closes any remaining un-taken stdio pipes through `io`.
        """
        if case .some(var p) = self.take_stdin():
            try:
                p.close(io)
            except:
                pass
        if case .some(var p) = self.take_stdout():
            try:
                p.close(io)
            except:
                pass
        if case .some(var p) = self.take_stderr():
            try:
                p.close(io)
            except:
                pass

    def wait[I: Io](mut self, mut io: I) raises IoError -> ExitStatus:
        """Asynchronously waits for the child to exit and reaps it cleanly."""
        if case .some(st) = self._exited:
            return st
        # Drop stdin so a child waiting on EOF does not deadlock.
        if case .some(var inp) = self.take_stdin():
            try:
                inp.close(io)
            except:
                pass
        if not io.supports_concurrency():
            return self._reap_blocking()
        while True:
            if case .some(st) = self.try_wait():
                return st
            try:
                io.io_wait_pid(self.pid)
            except err:
                if err == IoError.NOSYS or err == IoError.NOT_SUPPORTED:
                    break
                if case .some(st) = self.try_wait():
                    return st
                raise err
        var sleep_ns = UInt64(100_000)
        var polls = 0
        while True:
            if case .some(st) = self.try_wait():
                return st
            if polls < 4:
                io.io_yield()
            else:
                io.io_sleep_ns(sleep_ns)
                if sleep_ns < UInt64(2_000_000):
                    sleep_ns *= 2
            polls += 1

    def wait_stoppable[
        I: Io
    ](mut self, mut io: I, stop_token: StopToken) raises IoError -> ExitStatus:
        """Awaits child exit; if `stop_token` fires, sends `SIGKILL`, reaps child, and raises `IoError.STOPPED`.
        """
        if case .some(st) = self._exited:
            return st
        if stop_token.stop_requested():
            self.close_pipes(io)
            try:
                self.kill(Int32(_SIGKILL))
            except:
                pass
            try:
                _ = self._reap_blocking()
            except:
                pass
            raise IoError.STOPPED

        if not io.supports_concurrency():
            return self._reap_blocking()

        while True:
            if case .some(st) = self.try_wait():
                return st
            if stop_token.stop_requested():
                self.close_pipes(io)
                try:
                    self.kill(Int32(_SIGKILL))
                except:
                    pass
                try:
                    _ = self._reap_blocking()
                except:
                    pass
                raise IoError.STOPPED
            try:
                io.io_wait_pid_stoppable(self.pid, stop_token)
            except err:
                if (
                    err == IoError.STOPPED
                    or err == IoError.CANCELED
                    or stop_token.stop_requested()
                ):
                    self.close_pipes(io)
                    try:
                        self.kill(Int32(_SIGKILL))
                    except:
                        pass
                    try:
                        _ = self._reap_blocking()
                    except:
                        pass
                    raise IoError.STOPPED
                if err == IoError.NOSYS or err == IoError.NOT_SUPPORTED:
                    break
                if case .some(st) = self.try_wait():
                    return st
                raise err

        var sleep_ns = UInt64(100_000)
        var polls = 0
        while True:
            if case .some(st) = self.try_wait():
                return st
            if stop_token.stop_requested():
                self.close_pipes(io)
                try:
                    self.kill(Int32(_SIGKILL))
                except:
                    pass
                try:
                    _ = self._reap_blocking()
                except:
                    pass
                raise IoError.STOPPED
            if polls < 4:
                io.io_yield()
            else:
                io.io_sleep_ns(sleep_ns)
                if sleep_ns < UInt64(1_000_000):
                    sleep_ns *= 2
            polls += 1

    def wait_with_output[I: Io](mut self, mut io: I) raises IoError -> Output:
        """Closes stdin, drains piped stdout & stderr without deadlocking, and awaits child exit.
        """
        if case .some(var inp) = self.take_stdin():
            try:
                inp.close(io)
            except:
                pass

        var out_bytes = List[UInt8]()
        var err_bytes = List[UInt8]()
        var out_opt = self.take_stdout()
        var err_opt = self.take_stderr()

        var has_out = Bool(out_opt)
        var has_err = Bool(err_opt)

        if has_out and not has_err:
            var out_pipe = out_opt.unsafe_take()
            try:
                _ = out_pipe.read_to_end(io, out_bytes)
            except err:
                try:
                    out_pipe.close(io)
                except:
                    pass
                raise err
            out_pipe.close(io)
        elif has_err and not has_out:
            var err_pipe = err_opt.unsafe_take()
            try:
                _ = err_pipe.read_to_end(io, err_bytes)
            except err:
                try:
                    err_pipe.close(io)
                except:
                    pass
                raise err
            err_pipe.close(io)
        elif has_out and has_err:
            var out_pipe = out_opt.unsafe_take()
            var err_pipe = err_opt.unsafe_take()
            var out_open = True
            var err_open = True
            var tmp = List[UInt8]()
            tmp.resize(4096, UInt8(0))
            var tmp_ptr = tmp.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var out_raw = c_int(out_pipe.fd)
            var err_raw = c_int(err_pipe.fd)
            try:
                while out_open and err_open:
                    var progressed = False
                    if out_open:
                        inlined_assembly[
                            "",
                            NoneType,
                            constraints="r,~{memory}",
                            has_side_effect=True,
                        ](tmp_ptr)
                        var n = _posix_read_nb(
                            out_raw,
                            tmp_ptr.unsafe_bitcast[NoneType](),
                            len(tmp),
                        )
                        if n > 0:
                            for i in range(n):
                                out_bytes.append(tmp[i])
                            progressed = True
                        elif n == 0:
                            out_open = False
                            out_pipe.close(io)
                            progressed = True
                        else:
                            var e = IoError.from_errno(errno_val())
                            if e != IoError.INTR and not e.is_would_block():
                                raise e
                    if err_open:
                        inlined_assembly[
                            "",
                            NoneType,
                            constraints="r,~{memory}",
                            has_side_effect=True,
                        ](tmp_ptr)
                        var n = _posix_read_nb(
                            err_raw,
                            tmp_ptr.unsafe_bitcast[NoneType](),
                            len(tmp),
                        )
                        if n > 0:
                            for i in range(n):
                                err_bytes.append(tmp[i])
                            progressed = True
                        elif n == 0:
                            err_open = False
                            err_pipe.close(io)
                            progressed = True
                        else:
                            var e = IoError.from_errno(errno_val())
                            if e != IoError.INTR and not e.is_would_block():
                                raise e
                    if not progressed and out_open and err_open:
                        io.io_wait_readable_either(out_pipe.fd, err_pipe.fd)
                if out_open:
                    _ = out_pipe.read_to_end(io, out_bytes)
                    out_pipe.close(io)
                if err_open:
                    _ = err_pipe.read_to_end(io, err_bytes)
                    err_pipe.close(io)
            except err:
                try:
                    out_pipe.close(io)
                except:
                    pass
                try:
                    err_pipe.close(io)
                except:
                    pass
                raise err

        var st = self.wait(io)
        return Output(st, out_bytes^, err_bytes^)


def _cstr_to_string(ptr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]) -> String:
    var n = 0
    while ptr[unsafe_offset=n] != UInt8(0):
        n += 1
    var s = String(capacity_bytes=n)
    for i in range(n):
        s += chr(Int(ptr[unsafe_offset=i]))
    return s^


def _env_entry_key(entry: String) -> String:
    var b = entry.as_bytes()
    for i in range(len(b)):
        if b[i] == UInt8(ord("=")):
            return String(entry[byte=0:i])
    return entry.copy()


struct Command(Copyable, Movable):
    """Builder for spawning an async OS subprocess via `posix_spawnp`."""

    var program: String
    var _args: List[String]
    var _stdin: Stdio
    var _stdout: Stdio
    var _stderr: Stdio
    var _env_clear: Bool
    var _env_keys: List[String]
    var _env_vals: List[String]
    var _cwd: Optional[String]

    def __init__(out self, program: StringSpan):
        self.program = String(program)
        self._args = List[String]()
        self._stdin = Stdio.INHERIT
        self._stdout = Stdio.INHERIT
        self._stderr = Stdio.INHERIT
        self._env_clear = False
        self._env_keys = List[String]()
        self._env_vals = List[String]()
        self._cwd = None

    def arg(mut self, a: StringSpan):
        """Appends a single command-line argument."""
        self._args.append(String(a))

    def args(mut self, items: Span[String, _]):
        """Appends multiple command-line arguments."""
        for i in range(len(items)):
            self._args.append(items[i].copy())

    def env(mut self, key: StringSpan, val: StringSpan):
        """Sets or overrides environment variable `key=val` for the child process.
        """
        var k = String(key)
        var v = String(val)
        for i in range(len(self._env_keys)):
            if self._env_keys[i] == k:
                self._env_vals[i] = v^
                return
        self._env_keys.append(k^)
        self._env_vals.append(v^)

    def env_clear(mut self):
        """Clears the inherited environment for the child process."""
        self._env_clear = True
        self._env_keys.clear()
        self._env_vals.clear()

    def current_dir(mut self, path: StringSpan):
        """Sets the working directory for the child process (thread-safe via `posix_spawn_file_actions_addchdir_np`).
        """
        self._cwd = Optional(String(path))

    def stdin(mut self, cfg: Stdio):
        self._stdin = cfg

    def stdout(mut self, cfg: Stdio):
        self._stdout = cfg

    def stderr(mut self, cfg: Stdio):
        self._stderr = cfg

    def with_arg(var self, a: StringSpan) -> Self:
        self._args.append(String(a))
        return self^

    def with_env(var self, key: StringSpan, val: StringSpan) -> Self:
        self.env(key, val)
        return self^

    def with_env_clear(var self) -> Self:
        self.env_clear()
        return self^

    def with_current_dir(var self, path: StringSpan) -> Self:
        self.current_dir(path)
        return self^

    def with_stdin(var self, cfg: Stdio) -> Self:
        self._stdin = cfg
        return self^

    def with_stdout(var self, cfg: Stdio) -> Self:
        self._stdout = cfg
        return self^

    def with_stderr(var self, cfg: Stdio) -> Self:
        self._stderr = cfg
        return self^

    def spawn[I: Io](self, mut io: I) raises IoError -> Child:
        """Spawns the configured child process using `posix_spawnp` + non-blocking pipes.
        """
        if io.io_is_simulated():
            raise IoError.NOT_SUPPORTED
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            _ignore_sigpipe_once()

            # 128-byte aligned opaque buffer covers both macOS (8B pointer) and
            # Linux glibc/musl (80B struct) `posix_spawn_file_actions_t`.
            var fa_buf = Array[UInt64, 16](fill=UInt64(0))
            var fa_ptr = (
                fa_buf.unsafe_ptr()
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            var init_rc = external_call["posix_spawn_file_actions_init", c_int](
                fa_ptr
            )
            if init_rc != 0:
                raise IoError.from_errno(Int32(init_rc))

            var stdin_parent: c_int = -1
            var stdin_child: c_int = -1
            var stdout_parent: c_int = -1
            var stdout_child: c_int = -1
            var stderr_parent: c_int = -1
            var stderr_child: c_int = -1
            var dev_null = String("/dev/null\0")

            var setup_err = IoError.OK

            # Configure stdin
            if self._stdin == Stdio.PIPED:
                var fds = Array[c_int, 2](fill=c_int(-1))
                if (
                    _posix_pipe(
                        fds.unsafe_ptr().unsafe_origin_cast[
                            MutUnsafeUntrackedOrigin
                        ]()
                    )
                    != 0
                ):
                    setup_err = IoError.from_errno(errno_val())
                else:
                    stdin_child = fds[0]
                    stdin_parent = fds[1]
                    _ = _set_cloexec(stdin_child)
                    _ = _set_cloexec(stdin_parent)
                    _ = set_nonblocking(stdin_parent)
                    var rc1 = external_call[
                        "posix_spawn_file_actions_adddup2", c_int
                    ](fa_ptr, stdin_child, _STDIN_FILENO)
                    var rc2 = external_call[
                        "posix_spawn_file_actions_addclose", c_int
                    ](fa_ptr, stdin_parent)
                    if rc1 != 0:
                        setup_err = IoError.from_errno(Int32(rc1))
                    elif rc2 != 0:
                        setup_err = IoError.from_errno(Int32(rc2))
                    elif stdin_child != _STDIN_FILENO:
                        _ = external_call[
                            "posix_spawn_file_actions_addclose", c_int
                        ](fa_ptr, stdin_child)
            elif self._stdin == Stdio.NULL:
                var rc = external_call[
                    "posix_spawn_file_actions_addopen", c_int
                ](
                    fa_ptr,
                    _STDIN_FILENO,
                    dev_null.unsafe_ptr(),
                    O_RDONLY,
                    c_int(0),
                )
                if rc != 0:
                    setup_err = IoError.from_errno(Int32(rc))

            # Configure stdout
            if setup_err == IoError.OK and self._stdout == Stdio.PIPED:
                var fds = Array[c_int, 2](fill=c_int(-1))
                if (
                    _posix_pipe(
                        fds.unsafe_ptr().unsafe_origin_cast[
                            MutUnsafeUntrackedOrigin
                        ]()
                    )
                    != 0
                ):
                    setup_err = IoError.from_errno(errno_val())
                else:
                    stdout_parent = fds[0]
                    stdout_child = fds[1]
                    _ = _set_cloexec(stdout_parent)
                    _ = _set_cloexec(stdout_child)
                    _ = set_nonblocking(stdout_parent)
                    var rc1 = external_call[
                        "posix_spawn_file_actions_adddup2", c_int
                    ](fa_ptr, stdout_child, _STDOUT_FILENO)
                    var rc2 = external_call[
                        "posix_spawn_file_actions_addclose", c_int
                    ](fa_ptr, stdout_parent)
                    if rc1 != 0:
                        setup_err = IoError.from_errno(Int32(rc1))
                    elif rc2 != 0:
                        setup_err = IoError.from_errno(Int32(rc2))
                    elif stdout_child != _STDOUT_FILENO:
                        _ = external_call[
                            "posix_spawn_file_actions_addclose", c_int
                        ](fa_ptr, stdout_child)
            elif setup_err == IoError.OK and self._stdout == Stdio.NULL:
                var rc = external_call[
                    "posix_spawn_file_actions_addopen", c_int
                ](
                    fa_ptr,
                    _STDOUT_FILENO,
                    dev_null.unsafe_ptr(),
                    O_WRONLY,
                    c_int(0),
                )
                if rc != 0:
                    setup_err = IoError.from_errno(Int32(rc))

            # Configure stderr
            if setup_err == IoError.OK and self._stderr == Stdio.PIPED:
                var fds = Array[c_int, 2](fill=c_int(-1))
                if (
                    _posix_pipe(
                        fds.unsafe_ptr().unsafe_origin_cast[
                            MutUnsafeUntrackedOrigin
                        ]()
                    )
                    != 0
                ):
                    setup_err = IoError.from_errno(errno_val())
                else:
                    stderr_parent = fds[0]
                    stderr_child = fds[1]
                    _ = _set_cloexec(stderr_parent)
                    _ = _set_cloexec(stderr_child)
                    _ = set_nonblocking(stderr_parent)
                    var rc1 = external_call[
                        "posix_spawn_file_actions_adddup2", c_int
                    ](fa_ptr, stderr_child, _STDERR_FILENO)
                    var rc2 = external_call[
                        "posix_spawn_file_actions_addclose", c_int
                    ](fa_ptr, stderr_parent)
                    if rc1 != 0:
                        setup_err = IoError.from_errno(Int32(rc1))
                    elif rc2 != 0:
                        setup_err = IoError.from_errno(Int32(rc2))
                    elif stderr_child != _STDERR_FILENO:
                        _ = external_call[
                            "posix_spawn_file_actions_addclose", c_int
                        ](fa_ptr, stderr_child)
            elif setup_err == IoError.OK and self._stderr == Stdio.NULL:
                var rc = external_call[
                    "posix_spawn_file_actions_addopen", c_int
                ](
                    fa_ptr,
                    _STDERR_FILENO,
                    dev_null.unsafe_ptr(),
                    O_WRONLY,
                    c_int(0),
                )
                if rc != 0:
                    setup_err = IoError.from_errno(Int32(rc))

            var cwd_c = String("")
            if setup_err == IoError.OK:
                if case .some(ref cwd_path) = self._cwd:
                    if cwd_path.byte_length() == 0:
                        setup_err = IoError.INVAL
                    else:
                        cwd_c = String(cwd_path, "\0")
                        var rc = external_call[
                            "posix_spawn_file_actions_addchdir_np", c_int
                        ](fa_ptr, cwd_c.unsafe_ptr())
                        if rc != 0:
                            setup_err = IoError.from_errno(Int32(rc))

            if setup_err != IoError.OK:
                _ = external_call["posix_spawn_file_actions_destroy", c_int](
                    fa_ptr
                )
                _close_if_open(stdin_parent)
                _close_if_open(stdin_child)
                _close_if_open(stdout_parent)
                _close_if_open(stdout_child)
                _close_if_open(stderr_parent)
                _close_if_open(stderr_child)
                _ = cwd_c
                _ = dev_null
                _ = fa_buf
                raise setup_err

            # Build NUL-terminated argv array.
            var owned_args = List[String](capacity=len(self._args) + 1)
            owned_args.append(String(self.program, "\0"))
            for i in range(len(self._args)):
                owned_args.append(String(self._args[i], "\0"))
            var argv_ptrs = List[
                Optional[ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]]
            ](capacity=len(owned_args) + 1)
            for i in range(len(owned_args)):
                argv_ptrs.append(
                    Optional(
                        owned_args[i]
                        .unsafe_ptr()
                        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
                    )
                )
            argv_ptrs.append(None)

            # Build custom envp if env() / env_clear() was configured.
            var owned_env = List[String]()
            var envp_ptrs = List[
                Optional[ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]]
            ]()
            var envp = _get_host_environ()
            if self._env_clear or len(self._env_keys) > 0:
                if not self._env_clear:
                    if case .some(host_env_raw) = envp:
                        var env_arr = host_env_raw.unsafe_bitcast[
                            Optional[
                                ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]
                            ]
                        ]()
                        var idx = 0
                        while True:
                            var entry_opt = env_arr[unsafe_offset=idx]
                            guard case .some(entry_ptr) = entry_opt else:
                                break
                            idx += 1
                            var entry_str = _cstr_to_string(entry_ptr)
                            var k = _env_entry_key(entry_str)
                            var overridden = False
                            for j in range(len(self._env_keys)):
                                if self._env_keys[j] == k:
                                    overridden = True
                                    break
                            if not overridden:
                                owned_env.append(String(entry_str, "\0"))
                for j in range(len(self._env_keys)):
                    owned_env.append(
                        String(self._env_keys[j], "=", self._env_vals[j], "\0")
                    )
                envp_ptrs.reserve(len(owned_env) + 1)
                for j in range(len(owned_env)):
                    envp_ptrs.append(
                        Optional(
                            owned_env[j]
                            .unsafe_ptr()
                            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
                        )
                    )
                envp_ptrs.append(None)
                envp = Optional(
                    envp_ptrs.unsafe_ptr()
                    .unsafe_bitcast[NoneType]()
                    .unsafe_mut_cast[False]()
                    .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
                )

            var prog_c = String(self.program, "\0")
            var child_pid = c_int(0)
            var null_attr = Optional[
                ImmOpaquePointer[ImmUnsafeUntrackedOrigin]
            ]()

            var spawn_rc = external_call["posix_spawnp", c_int](
                Pointer(to=child_pid).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ](),
                prog_c.unsafe_ptr(),
                Optional(fa_ptr.unsafe_mut_cast[False]()),
                null_attr,
                argv_ptrs.unsafe_ptr(),
                envp,
            )

            _ = external_call["posix_spawn_file_actions_destroy", c_int](fa_ptr)
            _ = prog_c
            _ = owned_args
            _ = argv_ptrs
            _ = owned_env
            _ = envp_ptrs
            _ = cwd_c
            _ = dev_null
            _ = fa_buf

            # Parent always closes child ends of pipes.
            _close_if_open(stdin_child)
            _close_if_open(stdout_child)
            _close_if_open(stderr_child)

            if spawn_rc != 0:
                _close_if_open(stdin_parent)
                _close_if_open(stdout_parent)
                _close_if_open(stderr_parent)
                raise IoError.from_errno(Int32(spawn_rc))

            var in_opt: Optional[AsyncPipe] = None
            var out_opt: Optional[AsyncPipe] = None
            var err_opt: Optional[AsyncPipe] = None
            if stdin_parent >= 0:
                in_opt = Optional(AsyncPipe(Int32(stdin_parent)))
            if stdout_parent >= 0:
                out_opt = Optional(AsyncPipe(Int32(stdout_parent)))
            if stderr_parent >= 0:
                err_opt = Optional(AsyncPipe(Int32(stderr_parent)))
            return Child(Int32(child_pid), in_opt^, out_opt^, err_opt^)
        else:
            raise IoError.NOT_SUPPORTED

    def output[I: Io](self, mut io: I) raises IoError -> Output:
        """Spawns with piped stdout & stderr, collects output, and awaits exit.
        """
        var cmd = self.copy()
        if cmd._stdout == Stdio.INHERIT:
            cmd._stdout = Stdio.PIPED
        if cmd._stderr == Stdio.INHERIT:
            cmd._stderr = Stdio.PIPED
        var child = cmd.spawn(io)
        return child.wait_with_output(io)
