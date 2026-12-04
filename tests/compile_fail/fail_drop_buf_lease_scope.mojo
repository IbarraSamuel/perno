from std.memory import MutPointer, Pointer

from perno.core.linear import BufLease
from perno.core.traits import BufferRecycler


struct _DummyRecycler(BufferRecycler, Defaultable):
    def __init__(out self):
        pass

    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        pass


def _drop_buf_lease_scope_without_with():
    var data = UInt8(7)
    var rec = _DummyRecycler()
    var lease = BufLease(
        UInt16(0),
        UInt16(0),
        Pointer(to=data).unsafe_origin_cast[MutUntrackedOrigin](),
        1,
        UInt32(0),
    )
    var s = lease^.scope(rec)


def main():
    _drop_buf_lease_scope_without_with()
