"""Bounded stack-depth completion trampoline (`INLINE_DEPTH_LIMIT = 16`)."""

from std.memory import MutOpaquePointer, MutPointer, Pointer

from perno.core.header import IntrusiveOpHeader, IntrusiveOpQueue, WorkerHandle


comptime INLINE_DEPTH_LIMIT: UInt8 = 16


def _standalone_push_fn(
    shard: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
):
    shard.unsafe_bitcast[IntrusiveOpQueue]()[].push_back(op)


@inline(.never)
def _defer_standalone_drain(
    mut worker: WorkerHandle,
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
):
    """Drains deferred completions past `INLINE_DEPTH_LIMIT` for `WorkerHandle.standalone()`.

    Zero heap allocations: allocates a single stack `IntrusiveOpQueue` when
    depth first hits `INLINE_DEPTH_LIMIT`, temporarily binding `worker.shard_ptr`
    and `push_lifo_fn`/`push_fifo_fn` to it so any further nested deferrals or
    `push_lifo`/`push_fifo` calls append in O(1) without growing the call stack.
    """
    if worker._has_standalone_queue:
        if case .some(sp) = worker.shard_ptr:
            sp.unsafe_bitcast[IntrusiveOpQueue]()[].push_back(op)
        return

    var local_q = IntrusiveOpQueue()
    var q_ptr = Pointer(to=local_q).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    q_ptr[].push_back(op)
    var saved_shard = worker.shard_ptr
    var saved_lifo = worker.push_lifo_fn
    var saved_fifo = worker.push_fifo_fn
    worker.shard_ptr = q_ptr.unsafe_bitcast[NoneType]()
    worker.push_lifo_fn = _standalone_push_fn
    worker.push_fifo_fn = _standalone_push_fn
    worker._has_standalone_queue = True
    while case .some(next_op) = q_ptr[].pop_front():
        next_op[].complete(worker, next_op[].res, next_op[].flags)
    worker._has_standalone_queue = False
    worker.push_fifo_fn = saved_fifo
    worker.push_lifo_fn = saved_lifo
    worker.shard_ptr = saved_shard
    _ = local_q


@inline(.always)
def run_or_defer(
    mut worker: WorkerHandle,
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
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
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
):
    """Executes a previously deferred `IntrusiveOpHeader` completion."""
    op[].complete(worker, op[].res, op[].flags)
