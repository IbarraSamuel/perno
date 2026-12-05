from std.memory import Pointer

from perno.core.combinators import Just
from perno.core.linear import BufLease


def _drop_just_buf_lease():
    var data = UInt8(7)
    var lease = BufLease(
        UInt16(0),
        UInt16(0),
        Pointer(to=data).unsafe_origin_cast[MutUntrackedOrigin](),
        1,
        UInt32(0),
    )
    var j = Just(lease^)
    _ = j


def main():
    _drop_just_buf_lease()
