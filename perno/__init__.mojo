"""Perno — Thread-per-core, zero-allocation async I/O and compute runtime.

### Three-Tier API Stability (`Gap 13.8`, see `docs/compatibility.md`)
- **Tier 1 (`perno`)**: Curated application prelude (`<= 55` symbols) — `run`,
  `sim_run`, `SimRunResult`, `Runtime`, `RuntimeConfig`, `RuntimeHandle`,
  `ComputePool`, `TaskPriority`, `FiberIo`, `IoGroup`, `ScopedIoGroup`,
  `TaskTracker`, `TcpListener`/`TcpStream`/`RecvStream`, `UdpSocket`, `File`/
  `OpenOptions`, `UnixListener`/`UnixStream`, `Child`/`Command`/`AsyncPipe`/
  `Stdio`/`async_stdin`/`async_stdout`/`async_stderr`, `Closing*` guards,
  `SockAddr`, `Duration`, `Interval`, `MissedTickBehavior`, `IoError`/
  `IoErrorContext`, `StopSource`/`StopToken`, and fiber-native sync primitives
  (`AsyncMutex`, `AsyncSemaphore`, `AsyncRwLock`, `Broadcast`, `Notify`,
  `Watch`, `BoundedChannel`, `OneshotChannel`, `oneshot_channel`).
- **Tier 2 (`perno.spi`)**: Systems Programming Interface for custom proactors,
  `CoreShard`, `FiberExecutor`, `SlabAllocator`, `TimingWheel`, `CalibratedClock`,
  `IntrusiveOpHeader`, `WorkerHandle`, `split_disjoint_mut`, and Layer-0
  `Sender`/`Receiver`/`OperationState` plumbing.
- **Tier 3 (`perno.experimental`)**: Evolving kernel/diagnostic previews
  (`FiberSnapshot`, `UringTier`, `probe_linux_proactor_kind`, sanitizer hooks).
- **Internal (`perno._compat`)**: Isolated Mojo 1.3.0 compatibility shims.
"""

# ---------------------------------------------------------------------------- #
# Tier 1 — Curated Application Prelude (`Gap 13.8`)
# ---------------------------------------------------------------------------- #

from perno.core.duration import Duration
from perno.core.error import IoError, IoErrorContext
from perno.core.stop import StopSource, StopToken, TimeoutStopGuard
from perno.core.timer import Interval, MissedTickBehavior
from perno.fiber import FiberExecutor as _FiberExecutor, FiberIo
from perno.mem import LocalRc
from perno.io import (
    AsyncPipe,
    Child,
    ClosingFile,
    ClosingListener,
    ClosingPipe,
    ClosingStream,
    ClosingUdpSocket,
    ClosingUnixListener,
    ClosingUnixStream,
    Command,
    File,
    IoGroup,
    OpenOptions,
    RecvStream,
    ScopedIoGroup,
    SockAddr,
    Stdio,
    TaskTracker,
    TcpListener,
    TcpStream,
    UdpSocket,
    UnixListener,
    UnixStream,
    async_stderr,
    async_stdin,
    async_stdout,
)
from perno.proactor import (
    DefaultProactor as _DefaultProactor,
    ProactorConfig as _ProactorConfig,
    SimFaultConfig as _SimFaultConfig,
    SimProactor as _SimProactor,
)
from perno.sched import (
    ComputePool,
    CoreShard as _CoreShard,
    Runtime,
    RuntimeConfig,
    RuntimeHandle,
    TaskPriority,
)
from perno.sync import (
    AsyncMutex,
    AsyncRwLock,
    AsyncSemaphore,
    BoundedChannel,
    Broadcast,
    Notify,
    OneshotChannel,
    Watch,
    oneshot_channel,
)


# ---------------------------------------------------------------------------- #
# One-Line `perno.run` & `perno.sim_run` Entry Helpers
# ---------------------------------------------------------------------------- #


struct SimRunResult[R: Movable & Deinitable](Deinitable, Movable):
    """Result returned by `perno.sim_run` alongside verified DST invariants.

    All `SimProactor` invariants (`verify_zero_leaks()`, zero pending ops, and
    when `strict_fds=True`, zero leaked virtual FDs) are asserted before this
    value is returned.
    """

    var value: Self.R
    var seed: UInt64
    var virtual_now_ns: UInt64
    var open_fds: Int
    var zero_leaks: Bool

    def __init__(
        out self,
        var value: Self.R,
        seed: UInt64,
        virtual_now_ns: UInt64,
        open_fds: Int,
        zero_leaks: Bool,
    ):
        self.value = value^
        self.seed = seed
        self.virtual_now_ns = virtual_now_ns
        self.open_fds = open_fds
        self.zero_leaks = zero_leaks

    def into_value(deinit self) -> Self.R:
        """Consumes the wrapper and returns the inner fiber return value."""
        return self.value^


def run[
    R: Movable & Deinitable,
    F: def(mut FiberIo[_DefaultProactor]) raises -> R,
](
    var entry: F,
    config: RuntimeConfig = RuntimeConfig(),
    shard_idx: Int = 0,
) raises -> R:
    """One-line entry point: starts `Runtime[DefaultProactor]`, executes `entry`
    on a stackful fiber, and shuts down cleanly in `finally`.
    """
    with Runtime[_DefaultProactor](config) as rt:
        return rt[].run_fiber(entry^, shard_idx)


def run[
    R: Movable & Deinitable,
    F: def(mut FiberIo[_DefaultProactor]) raises IoError -> R,
](
    var entry: F,
    config: RuntimeConfig = RuntimeConfig(),
    shard_idx: Int = 0,
) raises -> R:
    """One-line entry point (`raises IoError` fiber closure)."""
    with Runtime[_DefaultProactor](config) as rt:
        return rt[].run_fiber(entry^, shard_idx)


def run[
    R: Movable & Deinitable,
    F: def(mut FiberIo[_DefaultProactor]) -> R,
](
    var entry: F,
    config: RuntimeConfig = RuntimeConfig(),
    shard_idx: Int = 0,
) raises -> R:
    """One-line entry point (non-raising fiber closure)."""
    with Runtime[_DefaultProactor](config) as rt:
        return rt[].run_fiber(entry^, shard_idx)


def sim_run[
    R: Movable & Deinitable,
    F: def(mut FiberIo[_SimProactor]) raises -> R,
](
    var entry: F,
    *,
    seed: UInt64 = 0x9E3779B97F4A7C15,
    faults: _SimFaultConfig = _SimFaultConfig(),
    strict_fds: Bool = True,
) raises -> SimRunResult[R]:
    """One-line Deterministic Simulation Testing runner.

    Creates a seeded `CoreShard[SimProactor]`, runs `entry` inside a
    `FiberExecutor`, tears down the executor, asserts `SimProactor` end-of-run
    invariants (zero buffer leaks, zero pending ops, zero open virtual FDs when
    `strict_fds=True`), and returns `SimRunResult[R]`.
    """
    var cfg = _ProactorConfig(seed=seed, sim_faults=faults.copy())
    var shard = _CoreShard[_SimProactor](config=cfg)
    var exec = _FiberExecutor(shard)
    var out = exec.run_fiber(entry^)
    deinit(exec^)
    shard.proactor_ref().assert_invariants(strict_fds=strict_fds)
    return SimRunResult[R](
        value=out^,
        seed=seed,
        virtual_now_ns=shard.proactor_ref().virtual_now_ns,
        open_fds=shard.proactor_ref().open_fd_count(),
        zero_leaks=shard.proactor_ref().verify_zero_leaks(),
    )


def sim_run[
    R: Movable & Deinitable,
    F: def(mut FiberIo[_SimProactor]) raises IoError -> R,
](
    var entry: F,
    *,
    seed: UInt64 = 0x9E3779B97F4A7C15,
    faults: _SimFaultConfig = _SimFaultConfig(),
    strict_fds: Bool = True,
) raises -> SimRunResult[R]:
    """One-line DST runner (`raises IoError` fiber closure)."""
    var cfg = _ProactorConfig(seed=seed, sim_faults=faults.copy())
    var shard = _CoreShard[_SimProactor](config=cfg)
    var exec = _FiberExecutor(shard)
    var out = exec.run_fiber(entry^)
    deinit(exec^)
    shard.proactor_ref().assert_invariants(strict_fds=strict_fds)
    return SimRunResult[R](
        value=out^,
        seed=seed,
        virtual_now_ns=shard.proactor_ref().virtual_now_ns,
        open_fds=shard.proactor_ref().open_fd_count(),
        zero_leaks=shard.proactor_ref().verify_zero_leaks(),
    )


def sim_run[
    R: Movable & Deinitable,
    F: def(mut FiberIo[_SimProactor]) -> R,
](
    var entry: F,
    *,
    seed: UInt64 = 0x9E3779B97F4A7C15,
    faults: _SimFaultConfig = _SimFaultConfig(),
    strict_fds: Bool = True,
) raises -> SimRunResult[R]:
    """One-line DST runner (non-raising fiber closure)."""
    var cfg = _ProactorConfig(seed=seed, sim_faults=faults.copy())
    var shard = _CoreShard[_SimProactor](config=cfg)
    var exec = _FiberExecutor(shard)
    var out = exec.run_fiber(entry^)
    deinit(exec^)
    shard.proactor_ref().assert_invariants(strict_fds=strict_fds)
    return SimRunResult[R](
        value=out^,
        seed=seed,
        virtual_now_ns=shard.proactor_ref().virtual_now_ns,
        open_fds=shard.proactor_ref().open_fd_count(),
        zero_leaks=shard.proactor_ref().verify_zero_leaks(),
    )


def sim_run[
    R: Movable & Deinitable,
    F: def(mut FiberIo[_SimProactor]) raises -> R,
](
    seed: UInt64,
    faults: _SimFaultConfig,
    var entry: F,
    strict_fds: Bool = True,
) raises -> SimRunResult[R]:
    """Positional `(seed, faults, entry)` overload of `perno.sim_run`."""
    return sim_run(
        entry^,
        seed=seed,
        faults=faults.copy(),
        strict_fds=strict_fds,
    )
