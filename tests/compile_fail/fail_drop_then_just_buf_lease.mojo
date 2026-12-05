from std.memory import Pointer

from perno.core.algebra import then
from perno.core.combinators import Just
from perno.core.linear import BufLease


def _pass_lease(var lease: BufLease) -> BufLease:
    return lease^


def _drop_then_just_buf_lease():
    var data = UInt8(7)
    var lease = BufLease(
        UInt16(0),
        UInt16(0),
        Pointer(to=data).unsafe_origin_cast[MutUntrackedOrigin](),
        1,
        UInt32(0),
    )
    var p = Just(lease^) | then(_pass_lease)
    _ = p


def main():
    _drop_then_just_buf_lease()
