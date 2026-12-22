"""Monomorphized `Proactor` trait, capability profile, configuration, and completion types."""

from std.atomic import Atomic
from std.ffi import c_int
from std.memory import (
    ImmOpaquePointer,
    ImmPointer,
    MutOpaquePointer,
    MutPointer,
)
from std.sys import CompilationTarget

from perno.core.error import IoError
from perno.core.header import IntrusiveOpHeader, WorkerHandle
from perno.core.linear import BufLease
from perno.core.traits import AsyncCancelSink, BufferRecycler
from perno.core.trampoline import run_or_defer
from perno.core.waker import DoorbellHandle
from perno.mem.clock import WallClock
from perno.sys.linux_uring import statx_t
from perno.sys.posix import errno_val
from perno.sys.random import fill_random as _sys_fill_random
from perno.sys.socket import MSG_DONTWAIT, iovec, msghdr, recv


comptime FAULT_SHORT_IO: UInt32 = 1 << 0
comptime FAULT_REORDER: UInt32 = 1 << 1
comptime FAULT_ENOBUFS: UInt32 = 1 << 2
comptime FAULT_DELAYED_NOTIF: UInt32 = 1 << 3
comptime FAULT_CANCEL_RACE: UInt32 = 1 << 4
comptime FAULT_BUF_INC: UInt32 = 1 << 5
comptime FAULT_UDP_LOSS: UInt32 = 1 << 6
comptime FAULT_UDP_DUP: UInt32 = 1 << 7
comptime FAULT_RESET: UInt32 = 1 << 8
comptime FAULT_CONNECT_FAIL: UInt32 = 1 << 9
comptime FAULT_TAIL_SPIKE: UInt32 = 1 << 10
comptime FAULT_ENOSPC: UInt32 = 1 << 11
comptime FAULT_EIO: UInt32 = 1 << 12
comptime FAULT_SCHED_SHUFFLE: UInt32 = 1 << 13
comptime FAULT_DNS: UInt32 = 1 << 14
comptime FAULT_ALL: UInt32 = 0xFFFF_FFFF


@inline(.always)
def _traits_splitmix64(mut state: UInt64) -> UInt64:
    state += 0x9E3779B97F4A7C15
    var z = state
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31)


enum RingProfile(Equatable, TrivialRegisterPassable, Writable):
    """Tuning profile guiding SQ/CQ sizing, polling, and batch thresholds."""

    case LOW_LATENCY
    case THROUGHPUT
    case MINIMAL_MEMORY

    def write_to(self, mut writer: Some[Writer]):
        match self:
            case .LOW_LATENCY:
                writer.write("RingProfile.LOW_LATENCY")
            case .THROUGHPUT:
                writer.write("RingProfile.THROUGHPUT")
            case .MINIMAL_MEMORY:
                writer.write("RingProfile.MINIMAL_MEMORY")


@fieldwise_init
struct KernelCaps(Copyable, Defaultable, Movable, Writable):
    """Probed or configured backend I/O capability matrix."""

    var tier: UInt8
    var has_multishot_accept: Bool
    var has_multishot_recv: Bool
    var has_pbuf_ring: Bool
    var has_pbuf_ring_inc: Bool
    var has_send_zc: Bool
    var has_napi: Bool
    var has_sqpoll: Bool
    var has_zcrx: Bool
    var supports_registered_buffers: Bool
    var supports_registered_files: Bool

    def __init__(out self):
        self.tier = 0
        self.has_multishot_accept = False
        self.has_multishot_recv = False
        self.has_pbuf_ring = False
        self.has_pbuf_ring_inc = False
        self.has_send_zc = False
        self.has_napi = False
        self.has_sqpoll = False
        self.has_zcrx = False
        self.supports_registered_buffers = False
        self.supports_registered_files = False

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "KernelCaps(tier=",
            self.tier,
            ", multishot_accept=",
            self.has_multishot_accept,
            ", multishot_recv=",
            self.has_multishot_recv,
            ", pbuf_ring_inc=",
            self.has_pbuf_ring_inc,
            ", send_zc=",
            self.has_send_zc,
            ", napi=",
            self.has_napi,
            ", sqpoll=",
            self.has_sqpoll,
            ", zcrx=",
            self.has_zcrx,
            ")",
        )


struct SimFaultConfig(Copyable, Movable):
    """Configurable fault-injection probabilities (`0..100`) and virtual latencies.
    """

    var short_io_pct: UInt8
    var reorder_pct: UInt8
    var enobufs_pct: UInt8
    var delayed_notif_pct: UInt8
    var cancel_race_pct: UInt8
    var buf_inc_pct: UInt8
    var min_delay_ns: UInt64
    var max_delay_ns: UInt64
    var udp_loss_pct: UInt8
    var udp_dup_pct: UInt8
    var reset_pct: UInt8
    var connect_fail_pct: UInt8
    var tail_spike_pct: UInt8
    var tail_spike_max_ns: UInt64
    var enospc_pct: UInt8
    var eio_pct: UInt8
    var sched_shuffle_pct: UInt8
    var rx_buf_cap: Int
    var dns_nxdomain_pct: UInt8
    var dns_delay_ns: UInt64
    var dns_failover_first_fail: Bool
    var fault_mask: UInt32

    def __init__(
        out self,
        short_io_pct: UInt8 = 0,
        reorder_pct: UInt8 = 0,
        enobufs_pct: UInt8 = 0,
        delayed_notif_pct: UInt8 = 0,
        cancel_race_pct: UInt8 = 0,
        buf_inc_pct: UInt8 = 0,
        min_delay_ns: UInt64 = 1_000,
        max_delay_ns: UInt64 = 50_000,
        udp_loss_pct: UInt8 = 0,
        udp_dup_pct: UInt8 = 0,
        reset_pct: UInt8 = 0,
        connect_fail_pct: UInt8 = 0,
        tail_spike_pct: UInt8 = 0,
        tail_spike_max_ns: UInt64 = 0,
        enospc_pct: UInt8 = 0,
        eio_pct: UInt8 = 0,
        sched_shuffle_pct: UInt8 = 0,
        rx_buf_cap: Int = 0,
        fault_mask: UInt32 = FAULT_ALL,
        dns_nxdomain_pct: UInt8 = 0,
        dns_delay_ns: UInt64 = 0,
        dns_failover_first_fail: Bool = False,
    ):
        self.short_io_pct = short_io_pct
        self.reorder_pct = reorder_pct
        self.enobufs_pct = enobufs_pct
        self.delayed_notif_pct = delayed_notif_pct
        self.cancel_race_pct = cancel_race_pct
        self.buf_inc_pct = buf_inc_pct
        self.min_delay_ns = min_delay_ns
        self.max_delay_ns = max_delay_ns
        self.udp_loss_pct = udp_loss_pct
        self.udp_dup_pct = udp_dup_pct
        self.reset_pct = reset_pct
        self.connect_fail_pct = connect_fail_pct
        self.tail_spike_pct = tail_spike_pct
        self.tail_spike_max_ns = tail_spike_max_ns
        self.enospc_pct = enospc_pct
        self.eio_pct = eio_pct
        self.sched_shuffle_pct = sched_shuffle_pct
        self.rx_buf_cap = rx_buf_cap
        self.dns_nxdomain_pct = dns_nxdomain_pct
        self.dns_delay_ns = dns_delay_ns
        self.dns_failover_first_fail = dns_failover_first_fail
        self.fault_mask = fault_mask

    @inline(.always)
    def has_fault(self, bit: UInt32) -> Bool:
        return (self.fault_mask & bit) != 0

    def with_mask(self, mask: UInt32) -> Self:
        """Returns a copy restricted to fault classes enabled in `mask`."""
        var out = self.copy()
        out.fault_mask = mask
        if (mask & FAULT_SHORT_IO) == 0:
            out.short_io_pct = 0
        if (mask & FAULT_REORDER) == 0:
            out.reorder_pct = 0
        if (mask & FAULT_ENOBUFS) == 0:
            out.enobufs_pct = 0
        if (mask & FAULT_DELAYED_NOTIF) == 0:
            out.delayed_notif_pct = 0
        if (mask & FAULT_CANCEL_RACE) == 0:
            out.cancel_race_pct = 0
        if (mask & FAULT_BUF_INC) == 0:
            out.buf_inc_pct = 0
        if (mask & FAULT_UDP_LOSS) == 0:
            out.udp_loss_pct = 0
        if (mask & FAULT_UDP_DUP) == 0:
            out.udp_dup_pct = 0
        if (mask & FAULT_RESET) == 0:
            out.reset_pct = 0
        if (mask & FAULT_CONNECT_FAIL) == 0:
            out.connect_fail_pct = 0
        if (mask & FAULT_TAIL_SPIKE) == 0:
            out.tail_spike_pct = 0
        if (mask & FAULT_ENOSPC) == 0:
            out.enospc_pct = 0
        if (mask & FAULT_EIO) == 0:
            out.eio_pct = 0
        if (mask & FAULT_SCHED_SHUFFLE) == 0:
            out.sched_shuffle_pct = 0
        if (mask & FAULT_DNS) == 0:
            out.dns_nxdomain_pct = 0
            out.dns_delay_ns = 0
            out.dns_failover_first_fail = False
        return out^

    @staticmethod
    def chaos() -> Self:
        """Preset exercising short I/O, reordering, -ENOBUFS, delayed NOTIF, and cancel races.
        """
        return Self(
            short_io_pct=35,
            reorder_pct=40,
            enobufs_pct=15,
            delayed_notif_pct=75,
            cancel_race_pct=30,
            buf_inc_pct=25,
            min_delay_ns=500,
            max_delay_ns=100_000,
        )

    @staticmethod
    def swarm(seed: UInt64) -> Self:
        """Swarm-testing preset: derives a deterministic subset of fault classes from `seed`.

        Records the active class bitmask in `fault_mask` so failures can be replayed
        verbatim via `PERNO_DST_SEED` + `PERNO_DST_FAULT_MASK`.
        """
        var st = seed if seed != 0 else UInt64(0x9E3779B97F4A7C15)
        var raw_mask = UInt32(_traits_splitmix64(st) & UInt64(0x3FFF))
        if raw_mask == 0:
            raw_mask = FAULT_SHORT_IO | FAULT_REORDER | FAULT_CANCEL_RACE
        var r1 = _traits_splitmix64(st)
        var r2 = _traits_splitmix64(st)
        var r3 = _traits_splitmix64(st)
        var cfg = Self(
            short_io_pct=UInt8(10 + Int(r1 % 45)),
            reorder_pct=UInt8(10 + Int((r1 >> 8) % 50)),
            enobufs_pct=UInt8(5 + Int((r1 >> 16) % 20)),
            delayed_notif_pct=UInt8(25 + Int((r1 >> 24) % 60)),
            cancel_race_pct=UInt8(10 + Int((r1 >> 32) % 40)),
            buf_inc_pct=UInt8(10 + Int((r1 >> 40) % 40)),
            min_delay_ns=UInt64(200 + Int((r1 >> 48) % 2_000)),
            max_delay_ns=UInt64(20_000 + Int((r2 & 0xFFFF) % 150_000)),
            udp_loss_pct=UInt8(5 + Int((r2 >> 16) % 25)),
            udp_dup_pct=UInt8(5 + Int((r2 >> 24) % 20)),
            reset_pct=UInt8(2 + Int((r2 >> 32) % 10)),
            connect_fail_pct=UInt8(5 + Int((r2 >> 40) % 15)),
            tail_spike_pct=UInt8(5 + Int((r2 >> 48) % 15)),
            tail_spike_max_ns=UInt64(500_000 + Int((r3 & 0xFFFF) * 50)),
            enospc_pct=UInt8(2 + Int((r3 >> 16) % 8)),
            eio_pct=UInt8(2 + Int((r3 >> 24) % 8)),
            sched_shuffle_pct=UInt8(15 + Int((r3 >> 32) % 50)),
            rx_buf_cap=0,
            fault_mask=raw_mask,
        )
        return cfg.with_mask(raw_mask)


comptime DEFAULT_PBUF_RING_ENTRIES: UInt32 = 256
comptime DEFAULT_PBUF_SIZE: UInt32 = 4096
comptime URING_MAX_PBUF_RING_ENTRIES: UInt32 = 32768
comptime SIM_MAX_PBUF_RING_ENTRIES: UInt32 = 65536


@inline(.always)
def round_up_pow2_pbuf_entries(
    raw: UInt32,
    default_entries: UInt32 = DEFAULT_PBUF_RING_ENTRIES,
    max_entries: UInt32 = 0,
) -> UInt32:
    """Rounds positive `raw` up to a power-of-two ring count (clamped to `max_entries` if > 0).
    """
    var target = raw if raw > 0 else default_entries
    if target == 0:
        target = DEFAULT_PBUF_RING_ENTRIES
    if max_entries > 0 and target > max_entries:
        target = max_entries
    var pow2: UInt32 = 1
    while pow2 < target and pow2 <= (UInt32(1) << 30):
        pow2 <<= 1
    if max_entries > 0 and pow2 > max_entries:
        pow2 >>= 1
        if pow2 == 0:
            pow2 = 1
    return pow2


struct ProactorConfig(Copyable, Movable):
    """Configuration for `Proactor` construction across Linux/macOS/Sim."""

    var sq_entries: UInt32
    var cq_entries: UInt32
    var profile: RingProfile
    var allow_epoll_fallback: Bool
    var enable_sqpoll: Bool
    var enable_napi: Bool
    var send_zc_threshold: Int
    var pbuf_ring_entries: UInt32
    var pbuf_size: UInt32
    var seed: UInt64
    var sim_faults: SimFaultConfig

    def __init__(
        out self,
        sq_entries: UInt32 = 256,
        cq_entries: UInt32 = 1024,
        profile: RingProfile = RingProfile.LOW_LATENCY,
        allow_epoll_fallback: Bool = False,
        enable_sqpoll: Bool = False,
        enable_napi: Bool = False,
        send_zc_threshold: Int = 3072,
        pbuf_ring_entries: UInt32 = 256,
        pbuf_size: UInt32 = 4096,
        seed: UInt64 = 0x9E3779B97F4A7C15,
        sim_faults: SimFaultConfig = SimFaultConfig(),
    ):
        self.sq_entries = sq_entries
        self.cq_entries = cq_entries
        self.profile = profile
        self.allow_epoll_fallback = allow_epoll_fallback
        self.enable_sqpoll = enable_sqpoll
        self.enable_napi = enable_napi
        self.send_zc_threshold = send_zc_threshold
        self.pbuf_ring_entries = pbuf_ring_entries
        self.pbuf_size = pbuf_size
        self.seed = seed
        self.sim_faults = sim_faults.copy()

    @inline(.always)
    def validated_pbuf_entries(self, max_entries: UInt32 = 0) -> Int:
        """Returns positive power-of-two `pbuf_ring_entries` (optionally clamped).
        """
        return Int(
            round_up_pow2_pbuf_entries(
                self.pbuf_ring_entries, DEFAULT_PBUF_RING_ENTRIES, max_entries
            )
        )

    @inline(.always)
    def validated_uring_pbuf_entries(self) -> Int:
        """Returns positive power-of-two `pbuf_ring_entries` clamped to Linux 32,768 limit.
        """
        return self.validated_pbuf_entries(URING_MAX_PBUF_RING_ENTRIES)

    @inline(.always)
    def validated_sim_pbuf_entries(self) -> Int:
        """Returns positive power-of-two `pbuf_ring_entries` for `SimProactor` (up to `UInt16` bid space 65,536).
        """
        return self.validated_pbuf_entries(SIM_MAX_PBUF_RING_ENTRIES)

    @inline(.always)
    def validated_pbuf_size(self) -> Int:
        """Returns positive per-buffer byte size (`DEFAULT_PBUF_SIZE` if zero).
        """
        return Int(self.pbuf_size) if self.pbuf_size > 0 else Int(
            DEFAULT_PBUF_SIZE
        )


@fieldwise_init
struct CompletionEvent(TrivialRegisterPassable):
    """Normalized completion tuple harvested by a `Proactor`."""

    var op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    var res: Int32
    var flags: UInt32


trait Proactor(AsyncCancelSink, BufferRecycler):
    """Zero-vtable per-shard I/O backend contract (`not Movable` in concrete impls).

    All `submit_*` methods accept `mut worker: WorkerHandle` so readiness-based
    backends can complete opportunistic non-blocking I/O inline via trampoline
    with zero extra poll syscalls.
    """

    comptime Fd = Int32

    def caps(self) -> KernelCaps:
        ...

    def should_flush_sq(self) -> Bool:
        ...

    def flush_sq(mut self) -> Int:
        ...

    def make_doorbell(
        mut self,
        park_state: MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin],
    ) -> DoorbellHandle:
        ...

    def submit_accept_multi(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        listen_fd: Int32,
        mut worker: WorkerHandle,
    ):
        ...

    def submit_recv(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        len: Int,
        mut worker: WorkerHandle,
    ):
        ...

    def submit_recv_buffered(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        bgid: UInt16,
        mut worker: WorkerHandle,
    ):
        ...

    def submit_send(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        len: Int,
        mut worker: WorkerHandle,
    ):
        ...

    def submit_connect(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        addr_ptr: ImmOpaquePointer[ImmUnsafeUntrackedOrigin],
        addr_len: UInt32,
        mut worker: WorkerHandle,
    ):
        ...

    def submit_file_read(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        len: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        ...

    def submit_file_write(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        len: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        ...

    def submit_fsync(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        full_sync: Bool,
        mut worker: WorkerHandle,
    ):
        ...

    def submit_close(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        mut worker: WorkerHandle,
    ):
        ...

    def submit_recv_from(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        """Submits an async `recvmsg` datagram receive (default: `NOT_SUPPORTED`).
        """
        run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_send_to(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        """Submits an async `sendmsg` datagram send (default: `NOT_SUPPORTED`).
        """
        run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_pipe_read(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        len: Int,
        mut worker: WorkerHandle,
    ):
        """Submits an async non-blocking POSIX pipe `read` (default: `NOT_SUPPORTED`).
        """
        run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_pipe_write(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        len: Int,
        mut worker: WorkerHandle,
    ):
        """Submits an async non-blocking POSIX pipe `write` (default: `NOT_SUPPORTED`).
        """
        run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_blocking(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        work_fn: BlockingWorkFn,
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        """Submits a blocking work item onto a bounded offload pool (default: `NOT_SUPPORTED`).
        """
        run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_openat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        flags: Int32,
        mode: Int32,
        mut worker: WorkerHandle,
    ):
        """Submits an async `openat(AT_FDCWD, path_cstr, flags, mode)` (default: `NOT_SUPPORTED`).
        """
        run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_statx(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        follow_symlinks: Bool,
        stat_buf: MutPointer[ProactorStatBuf, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        """Submits an async `statx`/`lstat` path query into `stat_buf` (default: `NOT_SUPPORTED`).
        """
        run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_mkdirat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        mode: Int32,
        mut worker: WorkerHandle,
    ):
        """Submits an async `mkdirat(AT_FDCWD, path_cstr, mode)` (default: `NOT_SUPPORTED`).
        """
        run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_unlinkat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        is_dir: Bool,
        mut worker: WorkerHandle,
    ):
        """Submits an async `unlinkat` (`unlink` or `rmdir`) (default: `NOT_SUPPORTED`).
        """
        run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_renameat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        src_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        dst_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        """Submits an async `renameat(AT_FDCWD, src, AT_FDCWD, dst)` (default: `NOT_SUPPORTED`).
        """
        run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_ftruncate(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        size: Int64,
        mut worker: WorkerHandle,
    ):
        """Submits an async `ftruncate(fd, size)` (default: `NOT_SUPPORTED`)."""
        run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_writev(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
        iovcnt: Int,
        mut worker: WorkerHandle,
    ):
        """Submits an async vectored `writev` (default: `NOT_SUPPORTED`)."""
        run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_readv(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        iov: MutPointer[iovec, MutUnsafeUntrackedOrigin],
        iovcnt: Int,
        mut worker: WorkerHandle,
    ):
        """Submits an async vectored `readv` (default: `NOT_SUPPORTED`)."""
        run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_proc_exit(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        pid: Int32,
        mut worker: WorkerHandle,
    ):
        """Submits an event-driven wait for process `pid` exit (default: `NOT_SUPPORTED`).
        """
        run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def take_lease_or_raise(
        mut self, bgid: UInt16, res: Int32, flags: UInt32
    ) raises IoError -> BufLease:
        """Materializes a linear `BufLease` from a buffered-recv completion (default: `NOT_SUPPORTED`).
        """
        _ = bgid
        _ = res
        _ = flags
        raise IoError.NOT_SUPPORTED

    def proactor_wall_now_ns(self) -> UInt64:
        """Returns Unix epoch wall-clock time in nanoseconds (virtual on `SimProactor`).
        """
        return WallClock.now_unix_ns()

    def fill_random(mut self, buf: Span[mut=True, UInt8, _]) raises IoError:
        """Fills `buf` with cryptographically secure OS random bytes (deterministic PRNG on `SimProactor`).
        """
        _sys_fill_random(buf)

    def try_recv(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
    ) -> Int32:
        """Non-blocking single `recv` probe (`>0` bytes, `0` EOF, or negative `IoError.code`).
        """
        if fd < 0:
            return IoError.BADF.code
        if length <= 0:
            return Int32(0)
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            while True:
                var n = recv(
                    c_int(fd),
                    buf.unsafe_bitcast[NoneType](),
                    length,
                    MSG_DONTWAIT,
                )
                if n >= 0:
                    return Int32(n)
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                return err.code
        else:
            return IoError.NOT_SUPPORTED.code

    def submit_poll_fd(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        events: Int16,
        mut worker: WorkerHandle,
    ):
        """Submits an async readiness poll (`POLLIN`/`POLLOUT`) on `fd` (default: `NOT_SUPPORTED`).
        """
        _ = fd
        _ = events
        run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_fstat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        stat_buf: MutPointer[ProactorStatBuf, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        """Submits an async `fstat(fd)` populating `stat_buf` (default: `NOT_SUPPORTED`).
        """
        _ = fd
        _ = stat_buf
        run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_openat_dirfd(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        dirfd: Int32,
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        flags: Int32,
        mode: Int32,
        mut worker: WorkerHandle,
    ):
        """Submits an async `openat(dirfd, path_cstr, flags, mode)` (default: `NOT_SUPPORTED`).
        """
        _ = dirfd
        _ = path_cstr
        _ = flags
        _ = mode
        run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_unlinkat_dirfd(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        dirfd: Int32,
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        is_dir: Bool,
        mut worker: WorkerHandle,
    ):
        """Submits an async `unlinkat(dirfd, path_cstr, flags)` (default: `NOT_SUPPORTED`).
        """
        _ = dirfd
        _ = path_cstr
        _ = is_dir
        run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)


comptime BlockingWorkFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin]
) thin -> Int32


@fieldwise_init
struct ProactorFileStat(Defaultable, TrivialRegisterPassable):
    """Normalized file status metadata produced across all `Proactor` backends.
    """

    var mode: UInt32
    var size: Int64
    var ino: UInt64
    var mtime_sec: Int64
    var mtime_nsec: Int64

    def __init__(out self):
        self.mode = 0
        self.size = 0
        self.ino = 0
        self.mtime_sec = 0
        self.mtime_nsec = 0


struct ProactorStatBuf(Copyable, Defaultable, Movable):
    """Stack-pinned result buffer bridging Linux `io_uring` `statx_t` and POSIX/Sim stat.
    """

    var statx: statx_t
    var norm: ProactorFileStat
    var has_norm: Bool
    var _empty_path: UInt8

    def __init__(out self):
        self.statx = statx_t()
        self.norm = ProactorFileStat()
        self.has_norm = False
        self._empty_path = UInt8(0)

    @inline(.always)
    def to_file_stat(self) -> ProactorFileStat:
        if self.has_norm:
            return self.norm
        return ProactorFileStat(
            self.statx.mode(),
            self.statx.size(),
            self.statx.ino(),
            self.statx.mtime_sec(),
            self.statx.mtime_nsec(),
        )
