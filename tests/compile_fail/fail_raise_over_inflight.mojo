from std.memory import Pointer

from perno.core.error import IoError
from perno.core.header import WorkerHandle
from perno.core.linear import InFlightOp
from perno.proactor.sim import SimProactor


def _may_fail() raises IoError:
    raise IoError.AGAIN


def _raise_while_inflight_live(
    mut proactor: SimProactor, mut worker: WorkerHandle
) raises IoError:
    var buf = UInt8(0)
    var op = InFlightOp[origin_of(buf), SimProactor](
        Pointer(to=buf),
        1,
        Int32(3),
    )
    _may_fail()
    _ = op^.await_complete(proactor, worker)


def main() raises:
    var sim = SimProactor(UInt64(1))
    var wh = WorkerHandle.standalone(sim.now_ns_ptr())
    try:
        _raise_while_inflight_live(sim, wh)
    except:
        pass
