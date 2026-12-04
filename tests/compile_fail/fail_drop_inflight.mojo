from std.memory import Pointer

from perno.core.linear import InFlightOp
from perno.proactor.sim import SimProactor


def _drop_inflight_without_consuming():
    var buf = UInt8(0)
    var op = InFlightOp[origin_of(buf), SimProactor](
        Pointer(to=buf),
        1,
        Int32(3),
    )
    _ = op.buf_len()


def main():
    _drop_inflight_without_consuming()
