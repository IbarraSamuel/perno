from std.memory import Pointer

from perno.core.header import IntrusiveOpHeader, OpKind, WorkerHandle
from perno.core.linear import OwnedInFlightOp
from perno.core.traits import AsyncCancelSink


struct _DummySink(AsyncCancelSink, Defaultable):
    def __init__(out self):
        pass

    def submit_cancel(
        mut self, target_op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
    ):
        pass

    def harvest_completions(
        mut self, max_events: Int, mut worker: WorkerHandle
    ) -> Int:
        return 0

    def poll_and_wait(
        mut self, timeout_ns: Optional[UInt64], mut worker: WorkerHandle
    ) -> Int:
        return 0


def _drop_owned_inflight():
    var hdr = IntrusiveOpHeader()
    var b = UInt8(0)
    var op = OwnedInFlightOp[_DummySink](
        Pointer(to=hdr).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=b).unsafe_origin_cast[MutUntrackedOrigin](),
        1,
        Int32(3),
        OpKind.RECV,
    )
    _ = op.is_done()


def main():
    _drop_owned_inflight()
