from perno_gpu.max_bridge import PinnedBufPool


def _use_pinned_buf_span_after_release() raises:
    var pool = PinnedBufPool(slot_count=2, slot_bytes=4096)
    var lease = pool.acquire()
    var sp = lease.as_span()
    lease^.release()
    _ = sp[0]


def main() raises:
    _use_pinned_buf_span_after_release()
