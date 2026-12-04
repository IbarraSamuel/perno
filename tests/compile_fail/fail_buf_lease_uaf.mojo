from std.memory import MutPointer, Pointer

from perno.core.linear import BufLease
from perno.core.traits import BufferRecycler


struct _DummyRecycler(BufferRecycler, Defaultable):
    def __init__(out self):
        pass

    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        pass


def _use_span_after_release():
    var mem: Array[UInt8, 4] = [10, 20, 30, 40]
    var raw = Pointer(to=mem[0]).unsafe_origin_cast[MutUntrackedOrigin]()
    var rec = _DummyRecycler()
    var lease = BufLease(UInt16(0), UInt16(1), raw, 4, UInt32(0))
    var sp = lease.as_span()
    lease^.release(rec)
    _ = sp[0]


def main():
    _use_span_after_release()
