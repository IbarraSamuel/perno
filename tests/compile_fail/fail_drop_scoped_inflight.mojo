from std.memory import MutPointer, Pointer

from perno.core.header import IntrusiveOpHeader, OpKind, WorkerHandle
from perno.core.linear import ScopedInFlightOp
from perno.proactor.sim import SimProactor


def _drop_scoped_inflight_without_with():
    var sim = SimProactor(UInt64(1))
    var wh = WorkerHandle.standalone(sim.now_ns_ptr())
    var buf = Array[UInt8, 8](fill=UInt8(0))
    var s = ScopedInFlightOp(
        buf.unsafe_ptr(), 8, Int32(3), sim, wh, OpKind.RECV
    )


def main():
    _drop_scoped_inflight_without_with()
