"""Bounded stack-depth completion trampoline (`INLINE_DEPTH_LIMIT = 16`)."""

from std.memory import MutPointer, Pointer

from perno.core.header import IntrusiveOpHeader, IntrusiveOpQueue, WorkerHandle


comptime INLINE_DEPTH_LIMIT: UInt8 = 16


@inline(.never)
def _defer_standalone_drain(
    mut worker: WorkerHandle,
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
):
    """Drains deferred completions past `INLINE_DEPTH_LIMIT` for `WorkerHandle.standalone()`.

    Zero heap allocations: allocates a single stack `IntrusiveOpQueue` when
    depth first hits `INLINE_DEPTH_LIMIT`, and any further nested deferrals
    append to it in O(1) without growing the call stack.
    """
    if worker._standalone_queue_addr != 0:
        var q_ptr = MutPointer[IntrusiveOpQueue, MutUntrackedOrigin](
            unsafe_from_address=Int(worker._standalone_queue_addr)
        )
        q_ptr[].push_back(op)
        return

    var local_q = IntrusiveOpQueue()
    var q_ptr = Pointer(to=local_q).unsafe_origin_cast[MutUntrackedOrigin]()
    q_ptr[].push_back(op)
    worker._standalone_queue_addr = UInt(Int(q_ptr))
    while case .some(next_op) = q_ptr[].pop_front():
        next_op[].complete(worker, next_op[].res, next_op[].flags)
    worker._standalone_queue_addr = 0
    _ = local_q


@inline(.always)
def run_or_defer(
    mut worker: WorkerHandle,
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    res: Int32,
    flags: UInt32 = 0,
):
    """Runs `op` completion inline if `inline_depth < 16`, else defers to LIFO slot.
    """
    if worker.inline_depth < INLINE_DEPTH_LIMIT:
        worker.inline_depth += 1
        op[].complete(worker, res, flags)
        worker.inline_depth -= 1
    else:
        op[].res = res
        op[].flags = flags
        if worker._is_standalone:
            _defer_standalone_drain(worker, op)
        else:
            worker.push_lifo(op)


@inline(.always)
def dispatch_deferred(
    mut worker: WorkerHandle,
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
):
    """Executes a previously deferred `IntrusiveOpHeader` completion."""
    op[].complete(worker, op[].res, op[].flags)
