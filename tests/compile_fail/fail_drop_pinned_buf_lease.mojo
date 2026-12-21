from perno_gpu.max_bridge import PinnedBufPool


def _drop_pinned_buf_lease_without_release() raises:
    var pool = PinnedBufPool(slot_count=2, slot_bytes=4096)
    var lease = pool.acquire()
    _ = lease.io_len()


def main() raises:
    _drop_pinned_buf_lease_without_release()
