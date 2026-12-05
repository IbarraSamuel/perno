from std.memory import Pointer

from perno.core.combinators import Just
from perno.core.linear import BufLease
from perno.resilience.senders import fallback_to


def _drop_fallback_stage_buf_lease():
    var data = UInt8(7)
    var lease = BufLease(
        UInt16(0),
        UInt16(0),
        Pointer(to=data).unsafe_origin_cast[MutUntrackedOrigin](),
        1,
        UInt32(0),
    )
    var stg = fallback_to(Just(lease^))
    _ = stg


def main():
    _drop_fallback_stage_buf_lease()
