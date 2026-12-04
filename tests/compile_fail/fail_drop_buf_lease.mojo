from std.memory import MutPointer, Pointer

from perno.core.linear import BufLease


def _drop_buf_lease_without_release():
    var data = UInt8(7)
    var lease = BufLease(
        UInt16(0),
        UInt16(0),
        Pointer(to=data).unsafe_origin_cast[MutUntrackedOrigin](),
        1,
        UInt32(0),
    )
    _ = lease.len


def main():
    _drop_buf_lease_without_release()
