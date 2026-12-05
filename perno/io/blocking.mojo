"""Cooperative off-reactor execution of short blocking syscalls (`getaddrinfo`, path ops).

`run_blocking(io, f, ctx)` runs `f(ctx)` on a dedicated OS thread while the
calling task cooperatively yields and sleeps on `io`, so the shard keeps
serving other tasks and its reactor never stalls on blocking libc calls.

- Zero TLS (`LD-5`): the capability `io` is passed explicitly.
- Deterministic under `SimProactor` and `EagerIo`: `f(ctx)` runs inline when
  `io.io_is_simulated()` or `not io.supports_concurrency()`.
- Never abandons the worker thread: the caller always waits for `f` to finish
  before returning or raising, so `ctx` may point into the caller's stack.

This is a stopgap helper for cold paths (DNS, `stat`, `open`, `mkdir`). Hot I/O
must keep using the proactor submit paths. Once the runtime-level blocking pool
lands (`1.1`, `SpawnBlockingSender`), this helper can route onto it instead of
spawning a thread per call.
"""

from std.atomic import Atomic, Ordering
from std.memory import MutOpaquePointer, MutPointer, Pointer

from perno.core.error import IoError
from perno.io.traits import Io
from perno.sys.arch import cpu_relax
from perno.sys.thread import Thread


comptime BlockingFn = def(MutOpaquePointer[MutUntrackedOrigin]) thin -> Int64
"""Blocking work item: returns `>= 0` on success or a negative `IoError` code."""

comptime _BLOCKING_SPIN_YIELDS: Int = 2
comptime _BLOCKING_MIN_SLEEP_NS: UInt64 = 20_000
comptime _BLOCKING_MAX_SLEEP_NS: UInt64 = 1_000_000


struct _BlockingCall(not Movable):
    """Caller-pinned rendezvous shared with the worker thread."""

    var f: BlockingFn
    var ctx: MutOpaquePointer[MutUntrackedOrigin]
    var result: Int64
    var done: Atomic[UInt8]

    def __init__(
        out self, f: BlockingFn, ctx: MutOpaquePointer[MutUntrackedOrigin]
    ):
        self.f = f
        self.ctx = ctx
        self.result = 0
        self.done = Atomic[UInt8](0)

    @inline(.always)
    def is_done(self) -> Bool:
        return self.done.load[ordering=Ordering.acquire]() != 0


def _blocking_call_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var call = arg.unsafe_bitcast[_BlockingCall]()
    var f = call[].f
    call[].result = f(call[].ctx)
    call[].done.store[ordering=Ordering.release](UInt8(1))
    return arg


@inline(.never)
def _raise_if_negative(rc: Int64) raises IoError -> Int64:
    if rc < 0:
        raise IoError(Int32(rc))
    return rc


def run_blocking[
    I: Io
](
    mut io: I,
    f: BlockingFn,
    ctx: MutOpaquePointer[MutUntrackedOrigin],
) raises IoError -> Int64:
    """Runs `f(ctx)` off the reactor thread, cooperatively suspending the caller.

    Returns `f`'s non-negative result, or raises `IoError(rc)` when `f`
    returns a negative code. Runs inline under `SimProactor` / `EagerIo` (or
    if thread creation fails), so results stay deterministic in DST.
    """
    if io.io_is_simulated() or not io.supports_concurrency():
        return _raise_if_negative(f(ctx))

    var call = _BlockingCall(f, ctx)
    var call_ptr = Pointer(to=call).unsafe_origin_cast[MutUntrackedOrigin]()
    var thread: Thread
    try:
        thread = Thread.spawn(
            _blocking_call_entry, call_ptr.unsafe_bitcast[NoneType]()
        )
    except:
        # Thread creation failed (e.g. `EAGAIN` under thread limits): degrade
        # gracefully by running inline rather than failing the operation.
        _ = call
        return _raise_if_negative(f(ctx))

    var pending_err = IoError.OK
    var spins = 0
    var sleep_ns = _BLOCKING_MIN_SLEEP_NS
    while not call_ptr[].is_done():
        if pending_err != IoError.OK:
            # The caller's task is being torn down (yield/sleep raised): we must
            # still wait for the worker because `ctx` may live on our stack.
            cpu_relax()
            continue
        try:
            if spins < _BLOCKING_SPIN_YIELDS:
                spins += 1
                io.io_yield()
            else:
                io.io_sleep_ns(sleep_ns)
                if sleep_ns < _BLOCKING_MAX_SLEEP_NS:
                    sleep_ns = sleep_ns * 2
        except err:
            pending_err = err
    _ = thread.join()
    var rc = call_ptr[].result
    _ = call
    if pending_err != IoError.OK:
        raise pending_err
    return _raise_if_negative(rc)
