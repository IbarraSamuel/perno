"""TigerBeetle-style Deterministic Simulation Testing (DST) `SimProactor`."""

from std.atomic import Atomic
from std.collections import Array
from std.ffi import c_int
from std.memory import (
    Allocation,
    ImmOpaquePointer,
    ImmPointer,
    Layout,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
)

from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    WorkerHandle,
)
from perno.core.linear import BufLease
from perno.core.trampoline import run_or_defer
from perno.core.waker import DoorbellHandle
from perno.proactor.traits import (
    KernelCaps,
    Proactor,
    ProactorConfig,
    SimFaultConfig,
)
from perno.sys.linux_uring import (
    IORING_CQE_BUFFER_SHIFT,
    IORING_CQE_F_BUFFER,
    IORING_CQE_F_BUF_MORE,
    IORING_CQE_F_MORE,
    IORING_CQE_F_NOTIF,
)
from perno.sys.socket import O_CREAT, O_TRUNC


comptime SIM_BUF_COUNT: Int = 64
comptime SIM_BUF_SIZE: Int = 4096


@inline(.always)
def _rotl64(x: UInt64, k: UInt64) -> UInt64:
    return (x << k) | (x >> (UInt64(64) - k))


@inline(.always)
def _splitmix64(mut state: UInt64) -> UInt64:
    state += 0x9E3779B97F4A7C15
    var z = state
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31)


struct Xoshiro256StarStar(Copyable, Movable):
    """Deterministic 256-bit PRNG driving `SimProactor` DST scheduling & faults.
    """

    var s0: UInt64
    var s1: UInt64
    var s2: UInt64
    var s3: UInt64

    def __init__(out self, seed: UInt64 = 0x123456789ABCDEF0):
        var sm = seed if seed != 0 else UInt64(0x9E3779B97F4A7C15)
        self.s0 = _splitmix64(sm)
        self.s1 = _splitmix64(sm)
        self.s2 = _splitmix64(sm)
        self.s3 = _splitmix64(sm)

    @inline(.always)
    def next_u64(mut self) -> UInt64:
        var result = _rotl64(self.s1 * 5, 7) * 9
        var t = self.s1 << 17
        self.s2 ^= self.s0
        self.s3 ^= self.s1
        self.s1 ^= self.s2
        self.s0 ^= self.s3
        self.s2 ^= t
        self.s3 = _rotl64(self.s3, 45)
        return result

    @inline(.always)
    def next_bound(mut self, bound: UInt64) -> UInt64:
        if bound <= 1:
            return 0
        return self.next_u64() % bound

    @inline(.always)
    def chance_pct(mut self, pct: UInt8) -> Bool:
        if pct == 0:
            return False
        if pct >= 100:
            return True
        return self.next_bound(100) < UInt64(pct)


@fieldwise_init
struct _SimEvent(Copyable, Movable):
    var op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
    var deliver_at_ns: UInt64
    var res: Int32
    var flags: UInt32
    var is_notif: Bool
    var bid: UInt16
    var has_bid: Bool
    var inc_more: Bool
    var seq: UInt64


@fieldwise_init
struct _SimRecvWaiter(Copyable, Movable):
    var op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
    var buf: MutPointer[UInt8, MutUntrackedOrigin]
    var length: Int


@fieldwise_init
struct _SimRecvBufWaiter(Copyable, Movable):
    var op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
    var bgid: UInt16


struct _SimVFile(Copyable, Movable):
    var path: String
    var data: List[UInt8]

    def __init__(out self, path: String):
        self.path = path
        self.data = List[UInt8]()


struct _SimFdEntry(Copyable, Movable):
    """Virtual socket, listener, or disk file backing `SimProactor` I/O."""

    var kind: UInt8  # 0=closed, 1=socket, 2=listener, 3=file
    var peer_fd: Int32
    var port: UInt16
    var vfile_idx: Int
    var closed: Bool
    var peer_closed: Bool
    var rx_buf: List[UInt8]
    var disk_buf: List[UInt8]
    var accept_queue: List[Int32]
    var accept_waiters: List[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]]
    var recv_waiters: List[_SimRecvWaiter]
    var recv_buf_waiters: List[_SimRecvBufWaiter]

    def __init__(
        out self,
        kind: UInt8 = 0,
        peer_fd: Int32 = -1,
        port: UInt16 = 0,
        vfile_idx: Int = -1,
    ):
        self.kind = kind
        self.peer_fd = peer_fd
        self.port = port
        self.vfile_idx = vfile_idx
        self.closed = False
        self.peer_closed = False
        self.rx_buf = List[UInt8]()
        self.disk_buf = List[UInt8]()
        self.accept_queue = List[Int32]()
        self.accept_waiters = List[
            MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
        ]()
        self.recv_waiters = List[_SimRecvWaiter]()
        self.recv_buf_waiters = List[_SimRecvBufWaiter]()


def _sim_doorbell_wake(ctx: MutOpaquePointer[MutUntrackedOrigin]):
    var count_ptr = ctx.unsafe_bitcast[Int]()
    count_ptr[] += 1


struct SimProactor(Deinitable, not Movable, Proactor):
    """Seeded deterministic simulation proactor for virtual net/disk/clock DST.
    """

    comptime Fd = Int32

    var config: ProactorConfig
    var faults: SimFaultConfig
    var rng: Xoshiro256StarStar
    var virtual_now_ns: UInt64
    var _next_seq: UInt64
    var _next_ephemeral_port: UInt16
    var _pending: List[_SimEvent]
    var _fds: List[_SimFdEntry]
    var _vfiles: List[_SimVFile]
    var _doorbell_wakes: Int
    var _sq_pending: Int
    var _sq_flushes: Int

    # Buffer pool + IOU_PBUF_RING_INC refcount tracking
    var _pool_mem: Allocation[UInt8]
    var allocated_slabs: Int
    var freed_slabs: Int
    var active_leases: Array[UInt16, SIM_BUF_COUNT]
    var kernel_done: Array[Bool, SIM_BUF_COUNT]
    var _buf_in_pool: Array[Bool, SIM_BUF_COUNT]
    var _next_bid: Int

    def __init__(
        out self,
        seed: UInt64 = 0x9E3779B97F4A7C15,
        config: ProactorConfig = ProactorConfig(),
    ):
        var actual_seed = (
            seed if seed != UInt64(0x9E3779B97F4A7C15) else config.seed
        )
        self.config = config.copy()
        self.config.seed = actual_seed
        self.faults = config.sim_faults.copy()
        self.rng = Xoshiro256StarStar(actual_seed)
        self.virtual_now_ns = 0
        self._next_seq = 1
        self._next_ephemeral_port = 40000
        self._pending = List[_SimEvent]()
        self._fds = List[_SimFdEntry]()
        self._vfiles = List[_SimVFile]()
        self._doorbell_wakes = 0
        self._sq_pending = 0
        self._sq_flushes = 0

        self._pool_mem = alloc(
            Layout[UInt8](length=SIM_BUF_COUNT * SIM_BUF_SIZE)
        )
        self.allocated_slabs = 0
        self.freed_slabs = 0
        self.active_leases = Array[UInt16, SIM_BUF_COUNT](fill=UInt16(0))
        self.kernel_done = Array[Bool, SIM_BUF_COUNT](fill=True)
        self._buf_in_pool = Array[Bool, SIM_BUF_COUNT](fill=True)
        self._next_bid = 0

    def __init__(
        out self,
        seed: UInt64,
        faults: SimFaultConfig,
        config: ProactorConfig = ProactorConfig(),
    ):
        self.config = config.copy()
        self.config.seed = seed
        self.config.sim_faults = faults.copy()
        self.faults = faults.copy()
        self.rng = Xoshiro256StarStar(seed)
        self.virtual_now_ns = 0
        self._next_seq = 1
        self._next_ephemeral_port = 40000
        self._pending = List[_SimEvent]()
        self._fds = List[_SimFdEntry]()
        self._vfiles = List[_SimVFile]()
        self._doorbell_wakes = 0
        self._sq_pending = 0
        self._sq_flushes = 0

        self._pool_mem = alloc(
            Layout[UInt8](length=SIM_BUF_COUNT * SIM_BUF_SIZE)
        )
        self.allocated_slabs = 0
        self.freed_slabs = 0
        self.active_leases = Array[UInt16, SIM_BUF_COUNT](fill=UInt16(0))
        self.kernel_done = Array[Bool, SIM_BUF_COUNT](fill=True)
        self._buf_in_pool = Array[Bool, SIM_BUF_COUNT](fill=True)
        self._next_bid = 0

    def __init__(
        out self,
        *,
        faults: SimFaultConfig,
        config: ProactorConfig = ProactorConfig(),
    ):
        self.config = config.copy()
        self.config.sim_faults = faults.copy()
        self.faults = faults.copy()
        self.rng = Xoshiro256StarStar(config.seed)
        self.virtual_now_ns = 0
        self._next_seq = 1
        self._next_ephemeral_port = 40000
        self._pending = List[_SimEvent]()
        self._fds = List[_SimFdEntry]()
        self._vfiles = List[_SimVFile]()
        self._doorbell_wakes = 0
        self._sq_pending = 0
        self._sq_flushes = 0

        self._pool_mem = alloc(
            Layout[UInt8](length=SIM_BUF_COUNT * SIM_BUF_SIZE)
        )
        self.allocated_slabs = 0
        self.freed_slabs = 0
        self.active_leases = Array[UInt16, SIM_BUF_COUNT](fill=UInt16(0))
        self.kernel_done = Array[Bool, SIM_BUF_COUNT](fill=True)
        self._buf_in_pool = Array[Bool, SIM_BUF_COUNT](fill=True)
        self._next_bid = 0

    def __deinit__(deinit self):
        dealloc(self._pool_mem^)

    @inline(.always)
    def now_ns_ptr(self) -> ImmPointer[UInt64, MutUntrackedOrigin]:
        return Pointer(to=self.virtual_now_ns).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

    @inline(.always)
    def advance_clock(mut self, delta_ns: UInt64):
        self.virtual_now_ns += delta_ns

    @inline(.always)
    def pending_count(self) -> Int:
        var total = len(self._pending)
        for i in range(len(self._fds)):
            total += (
                len(self._fds[i].recv_waiters)
                + len(self._fds[i].recv_buf_waiters)
                + len(self._fds[i].accept_waiters)
            )
        return total

    @inline(.always)
    def doorbell_wake_count(self) -> Int:
        return self._doorbell_wakes

    @inline(.always)
    def active_lease_total(self) -> Int:
        var total = 0
        for i in range(SIM_BUF_COUNT):
            total += Int(self.active_leases[i])
        return total

    @inline(.always)
    def verify_zero_leaks(self) -> Bool:
        return (
            self.allocated_slabs == self.freed_slabs
            and self.active_lease_total() == 0
        )

    def caps(self) -> KernelCaps:
        var c = KernelCaps()
        c.tier = 4
        c.has_multishot_accept = True
        c.has_multishot_recv = True
        c.has_pbuf_ring = True
        c.has_pbuf_ring_inc = True
        c.has_send_zc = True
        c.supports_registered_buffers = True
        c.supports_registered_files = True
        return c^

    @inline(.always)
    def should_flush_sq(self) -> Bool:
        return self._sq_pending > 0

    @inline(.always)
    def flush_sq(mut self) -> Int:
        var n = self._sq_pending
        self._sq_pending = 0
        if n > 0:
            self._sq_flushes += 1
        return n

    def make_doorbell(
        mut self, park_state: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    ) -> DoorbellHandle:
        return DoorbellHandle(
            park_state,
            _sim_doorbell_wake,
            Pointer(to=self._doorbell_wakes)
            .unsafe_origin_cast[MutUntrackedOrigin]()
            .unsafe_bitcast[NoneType](),
        )

    # ===-------------------------------------------------------------------===#
    # Virtual Network & Disk Management
    # ===-------------------------------------------------------------------===#

    def create_socket_pair(mut self) -> Tuple[Int32, Int32]:
        """Creates a pair of connected bidirectional virtual stream sockets."""
        var fd_a = Int32(len(self._fds))
        var fd_b = fd_a + 1
        self._fds.append(_SimFdEntry(1, fd_b))
        self._fds.append(_SimFdEntry(1, fd_a))
        return (fd_a, fd_b)

    def create_listener(mut self) -> Int32:
        var fd = Int32(len(self._fds))
        self._fds.append(_SimFdEntry(2, -1))
        return fd

    def enqueue_incoming_conn(mut self, listen_fd: Int32, accepted_fd: Int32):
        var idx = Int(listen_fd)
        if idx >= 0 and idx < len(self._fds):
            if len(self._fds[idx].accept_waiters) > 0:
                var op = self._fds[idx].accept_waiters[0]
                for i in range(1, len(self._fds[idx].accept_waiters)):
                    self._fds[idx].accept_waiters[i - 1] = self._fds[
                        idx
                    ].accept_waiters[i]
                _ = self._fds[idx].accept_waiters.pop()
                var delay = self._sample_delay()
                self._schedule_event(op, delay, accepted_fd, 0)
            else:
                self._fds[idx].accept_queue.append(accepted_fd)

    def virtual_tcp_bind(
        mut self, port_req: UInt16 = 0
    ) raises IoError -> Int32:
        """Binds a virtual listener socket in `SimProactor`'s deterministic port table.
        """
        var port = port_req
        if port == UInt16(0):
            for _ in range(65535):
                var cand = self._next_ephemeral_port
                self._next_ephemeral_port += 1
                if self._next_ephemeral_port < UInt16(1024):
                    self._next_ephemeral_port = UInt16(40000)
                var in_use = False
                for i in range(len(self._fds)):
                    if (
                        self._fds[i].kind == 2
                        and not self._fds[i].closed
                        and self._fds[i].port == cand
                    ):
                        in_use = True
                        break
                if not in_use:
                    port = cand
                    break
            if port == UInt16(0):
                raise IoError.ADDRINUSE
        else:
            for i in range(len(self._fds)):
                if (
                    self._fds[i].kind == 2
                    and not self._fds[i].closed
                    and self._fds[i].port == port
                ):
                    raise IoError.ADDRINUSE
        var fd = Int32(len(self._fds))
        self._fds.append(_SimFdEntry(kind=2, peer_fd=-1, port=port))
        return fd

    def virtual_tcp_local_port(self, listen_fd: Int32) raises IoError -> UInt16:
        """Returns the virtual bound port for `listen_fd`."""
        var idx = Int(listen_fd)
        if idx >= 0 and idx < len(self._fds) and self._fds[idx].kind == 2:
            return self._fds[idx].port
        raise IoError.BADF

    def virtual_tcp_connect(
        mut self, target_port: UInt16
    ) raises IoError -> Int32:
        """Connects a virtual client socket to a virtual listener bound on `target_port`.
        """
        var lfd: Int32 = -1
        for i in range(len(self._fds)):
            if (
                self._fds[i].kind == 2
                and not self._fds[i].closed
                and self._fds[i].port == target_port
            ):
                lfd = Int32(i)
                break
        if lfd < 0:
            raise IoError.CONNREFUSED
        var pair = self.create_socket_pair()
        var cli_fd = pair[0]
        var srv_fd = pair[1]
        self.enqueue_incoming_conn(lfd, srv_fd)
        return cli_fd

    def virtual_file_open(
        mut self, path: String, flags: c_int
    ) raises IoError -> Int32:
        """Opens or creates an in-memory virtual file in `SimProactor`'s virtual FS.
        """
        var vidx = -1
        for i in range(len(self._vfiles)):
            if self._vfiles[i].path == path:
                vidx = i
                break
        if vidx < 0:
            if (flags & O_CREAT) == c_int(0):
                raise IoError.NOENT
            vidx = len(self._vfiles)
            self._vfiles.append(_SimVFile(path))
        elif (flags & O_TRUNC) != c_int(0):
            self._vfiles[vidx].data.clear()
        var fd = Int32(len(self._fds))
        self._fds.append(
            _SimFdEntry(kind=3, peer_fd=-1, port=0, vfile_idx=vidx)
        )
        return fd

    def close_fd(mut self, fd: Int32):
        """Immediately closes `fd`, notifies its peer of EOF, and wakes parked waiters.
        """
        var idx = Int(fd)
        if idx < 0 or idx >= len(self._fds):
            return
        self._fds[idx].closed = True
        while len(self._fds[idx].recv_waiters) > 0:
            var w = self._fds[idx].recv_waiters[0].copy()
            for i in range(1, len(self._fds[idx].recv_waiters)):
                self._fds[idx].recv_waiters[i - 1] = (
                    self._fds[idx].recv_waiters[i].copy()
                )
            _ = self._fds[idx].recv_waiters.pop()
            self._schedule_event(w.op, UInt64(0), IoError.CANCELED.code, 0)
        while len(self._fds[idx].recv_buf_waiters) > 0:
            var w = self._fds[idx].recv_buf_waiters[0].copy()
            for i in range(1, len(self._fds[idx].recv_buf_waiters)):
                self._fds[idx].recv_buf_waiters[i - 1] = (
                    self._fds[idx].recv_buf_waiters[i].copy()
                )
            _ = self._fds[idx].recv_buf_waiters.pop()
            self._schedule_event(w.op, UInt64(0), IoError.CANCELED.code, 0)
        while len(self._fds[idx].accept_waiters) > 0:
            var aop = self._fds[idx].accept_waiters[0]
            for i in range(1, len(self._fds[idx].accept_waiters)):
                self._fds[idx].accept_waiters[i - 1] = self._fds[
                    idx
                ].accept_waiters[i]
            _ = self._fds[idx].accept_waiters.pop()
            self._schedule_event(aop, UInt64(0), IoError.CANCELED.code, 0)
        if self._fds[idx].kind == 1:
            var peer = Int(self._fds[idx].peer_fd)
            if peer >= 0 and peer < len(self._fds):
                self._fds[peer].peer_closed = True
                self._drain_recv_waiters(peer)

    def create_file(mut self, initial_size: Int = 0) -> Int32:
        var fd = Int32(len(self._fds))
        var entry = _SimFdEntry(3, -1)
        if initial_size > 0:
            entry.disk_buf.resize(initial_size, UInt8(0))
        self._fds.append(entry^)
        return fd

    def file_size(self, fd: Int32) -> Int:
        var idx = Int(fd)
        if idx >= 0 and idx < len(self._fds) and self._fds[idx].kind == 3:
            var vidx = self._fds[idx].vfile_idx
            if vidx >= 0 and vidx < len(self._vfiles):
                return len(self._vfiles[vidx].data)
            return len(self._fds[idx].disk_buf)
        return 0

    def push_rx_bytes(
        mut self, fd: Int32, ptr: ImmPointer[UInt8, _], length: Int
    ):
        var idx = Int(fd)
        if idx >= 0 and idx < len(self._fds):
            for i in range(length):
                self._fds[idx].rx_buf.append(ptr[unsafe_offset=i])
            self._drain_recv_waiters(idx)

    # ===-------------------------------------------------------------------===#
    # Buffer Pool & IOU_PBUF_RING_INC Accounting
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def buf_ptr(self, bid: UInt16) -> MutPointer[UInt8, MutUntrackedOrigin]:
        return (
            self._pool_mem.unsafe_ptr()
            .unsafe_offset(Int(bid) * SIM_BUF_SIZE)
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )

    def _alloc_bid(mut self) -> Optional[UInt16]:
        for step in range(SIM_BUF_COUNT):
            var bid = (self._next_bid + step) % SIM_BUF_COUNT
            if self._buf_in_pool[bid]:
                self._buf_in_pool[bid] = False
                self._next_bid = (bid + 1) % SIM_BUF_COUNT
                return UInt16(bid)
        return None

    def acquire_buf_lease(
        mut self,
        bgid: UInt16,
        bid: UInt16,
        length: Int,
        flags: UInt32 = 0,
        inc_more: Bool = False,
    ) -> BufLease:
        """Issues a linear `BufLease` for `bid` (`active_leases[bid]++`)."""
        var b = Int(bid) % SIM_BUF_COUNT
        self._buf_in_pool[b] = False
        self.active_leases[b] += 1
        self.allocated_slabs += 1
        self.kernel_done[b] = not inc_more
        return BufLease(bgid, UInt16(b), self.buf_ptr(UInt16(b)), length, flags)

    def mark_kernel_done(mut self, bid: UInt16):
        """Marks `bid` finished by kernel (`IOU_PBUF_RING_INC` final slice)."""
        var b = Int(bid) % SIM_BUF_COUNT
        self.kernel_done[b] = True
        if self.active_leases[b] == 0 and not self._buf_in_pool[b]:
            self._buf_in_pool[b] = True
            self.freed_slabs += 1

    def take_lease_from_cqe(
        mut self, bgid: UInt16, res: Int32, flags: UInt32
    ) -> Optional[BufLease]:
        """Materializes a `BufLease` from a `recv_buffered` CQE result & flags.
        """
        if res <= 0 or (flags & IORING_CQE_F_BUFFER) == 0:
            return None
        var bid = UInt16((flags >> IORING_CQE_BUFFER_SHIFT) & 0xFFFF)
        return BufLease(bgid, bid, self.buf_ptr(bid), Int(res), flags)

    def take_lease_or_raise(
        mut self, bgid: UInt16, res: Int32, flags: UInt32
    ) raises IoError -> BufLease:
        """Materializes a `BufLease` or raises `IoError` if CQE failed."""
        if res < 0:
            raise IoError(res)
        if res == 0 or (flags & IORING_CQE_F_BUFFER) == 0:
            raise IoError.EOF
        var bid = UInt16((flags >> IORING_CQE_BUFFER_SHIFT) & 0xFFFF)
        return BufLease(bgid, bid, self.buf_ptr(bid), Int(res), flags)

    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        """Decrements `active_leases[bid]`; returns buffer only when `active == 0 and kernel_done`.
        """
        var b = Int(bid) % SIM_BUF_COUNT
        if self.active_leases[b] > 0:
            self.active_leases[b] -= 1
        if (
            self.active_leases[b] == 0
            and self.kernel_done[b]
            and not self._buf_in_pool[b]
        ):
            self._buf_in_pool[b] = True
            self.freed_slabs += 1

    # ===-------------------------------------------------------------------===#
    # Internal Event Scheduling
    # ===-------------------------------------------------------------------===#

    def _sample_delay(mut self) -> UInt64:
        var span = (
            self.faults.max_delay_ns
            - self.faults.min_delay_ns if self.faults.max_delay_ns
            > self.faults.min_delay_ns else UInt64(0)
        )
        var base = self.faults.min_delay_ns + (
            self.rng.next_bound(span + 1) if span > 0 else UInt64(0)
        )
        if self.faults.reorder_pct > 0 and self.rng.chance_pct(
            self.faults.reorder_pct
        ):
            # Randomize earlier/later delivery within [100ns, max_delay*2]
            return UInt64(100) + self.rng.next_bound(
                self.faults.max_delay_ns * 2 + 1
            )
        return base

    def _schedule_event(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        delay_ns: UInt64,
        res: Int32,
        flags: UInt32 = 0,
        is_notif: Bool = False,
        bid: UInt16 = 0,
        has_bid: Bool = False,
        inc_more: Bool = False,
    ):
        var seq = self._next_seq
        self._next_seq += 1
        self._pending.append(
            _SimEvent(
                op=op,
                deliver_at_ns=self.virtual_now_ns + delay_ns,
                res=res,
                flags=flags,
                is_notif=is_notif,
                bid=bid,
                has_bid=has_bid,
                inc_more=inc_more,
                seq=seq,
            )
        )

    @inline(.always)
    def _apply_short_len(mut self, total: Int) -> Int:
        if total <= 1:
            return total
        if self.rng.chance_pct(self.faults.short_io_pct):
            return 1 + Int(self.rng.next_bound(UInt64(total - 1)))
        return total

    def _drain_recv_waiters(mut self, idx: Int):
        """Wakes parked `recv` and `recv_buffered` waiters when data or peer EOF arrives.
        """
        if idx < 0 or idx >= len(self._fds) or self._fds[idx].kind != 1:
            return
        while (
            len(self._fds[idx].recv_waiters) > 0
            or len(self._fds[idx].recv_buf_waiters) > 0
        ):
            var progressed = False
            if len(self._fds[idx].recv_waiters) > 0:
                var avail = len(self._fds[idx].rx_buf)
                if avail > 0:
                    var w = self._fds[idx].recv_waiters[0].copy()
                    for i in range(1, len(self._fds[idx].recv_waiters)):
                        self._fds[idx].recv_waiters[i - 1] = (
                            self._fds[idx].recv_waiters[i].copy()
                        )
                    _ = self._fds[idx].recv_waiters.pop()
                    var n = self._apply_short_len(
                        w.length if w.length <= avail else avail
                    )
                    for i in range(n):
                        w.buf[unsafe_offset=i] = self._fds[idx].rx_buf[i]
                    var rem = avail - n
                    for i in range(rem):
                        self._fds[idx].rx_buf[i] = self._fds[idx].rx_buf[n + i]
                    for _ in range(n):
                        _ = self._fds[idx].rx_buf.pop()
                    var delay = self._sample_delay()
                    self._schedule_event(w.op, delay, Int32(n), 0)
                    progressed = True
                elif self._fds[idx].peer_closed:
                    var w = self._fds[idx].recv_waiters[0].copy()
                    for i in range(1, len(self._fds[idx].recv_waiters)):
                        self._fds[idx].recv_waiters[i - 1] = (
                            self._fds[idx].recv_waiters[i].copy()
                        )
                    _ = self._fds[idx].recv_waiters.pop()
                    var delay = self._sample_delay()
                    self._schedule_event(w.op, delay, 0, 0)
                    progressed = True

            if len(self._fds[idx].recv_buf_waiters) > 0:
                var avail = len(self._fds[idx].rx_buf)
                if avail > 0:
                    var w = self._fds[idx].recv_buf_waiters[0].copy()
                    for i in range(1, len(self._fds[idx].recv_buf_waiters)):
                        self._fds[idx].recv_buf_waiters[i - 1] = (
                            self._fds[idx].recv_buf_waiters[i].copy()
                        )
                    _ = self._fds[idx].recv_buf_waiters.pop()
                    self._complete_recv_buffered_from_rx(idx, w.op, w.bgid)
                    progressed = True
                elif self._fds[idx].peer_closed:
                    var w = self._fds[idx].recv_buf_waiters[0].copy()
                    for i in range(1, len(self._fds[idx].recv_buf_waiters)):
                        self._fds[idx].recv_buf_waiters[i - 1] = (
                            self._fds[idx].recv_buf_waiters[i].copy()
                        )
                    _ = self._fds[idx].recv_buf_waiters.pop()
                    var delay = self._sample_delay()
                    self._schedule_event(w.op, delay, 0, 0)
                    progressed = True

            if not progressed:
                break

    def _complete_recv_buffered_from_rx(
        mut self,
        idx: Int,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        bgid: UInt16,
    ):
        var bid_opt = self._alloc_bid()
        guard case .some(bid) = bid_opt else:
            var delay = self._sample_delay()
            self._schedule_event(op, delay, IoError.NO_BUFS.code, 0)
            return

        var dst = self.buf_ptr(bid)
        var avail = len(self._fds[idx].rx_buf)
        var actual = self._apply_short_len(
            avail if avail <= SIM_BUF_SIZE else SIM_BUF_SIZE
        )
        for i in range(actual):
            dst[unsafe_offset=i] = self._fds[idx].rx_buf[i]
        if actual > 0:
            var rem = avail - actual
            for i in range(rem):
                self._fds[idx].rx_buf[i] = self._fds[idx].rx_buf[actual + i]
            for _ in range(actual):
                _ = self._fds[idx].rx_buf.pop()

        if actual <= 0:
            self._buf_in_pool[Int(bid)] = True
            self.kernel_done[Int(bid)] = True
            var delay = self._sample_delay()
            self._schedule_event(op, delay, Int32(actual), 0)
            return

        var inc_more = self.rng.chance_pct(self.faults.buf_inc_pct)
        self.kernel_done[Int(bid)] = not inc_more
        var flags = IORING_CQE_F_BUFFER | (
            UInt32(bid) << IORING_CQE_BUFFER_SHIFT
        )
        if inc_more:
            flags |= IORING_CQE_F_BUF_MORE
        var delay = self._sample_delay()
        self._schedule_event(
            op,
            delay,
            Int32(actual),
            flags,
            is_notif=False,
            bid=bid,
            has_bid=True,
            inc_more=inc_more,
        )

    # ===-------------------------------------------------------------------===#
    # Proactor Submissions
    # ===-------------------------------------------------------------------===#

    def submit_accept_multi(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        listen_fd: Int32,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.ACCEPT
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        var idx = Int(listen_fd)
        if idx >= 0 and idx < len(self._fds) and self._fds[idx].kind == 2:
            if self._fds[idx].closed:
                var delay = self._sample_delay()
                self._schedule_event(op, delay, IoError.BADF.code, 0)
                return
            if len(self._fds[idx].accept_queue) > 0:
                var accepted = self._fds[idx].accept_queue[0]
                for i in range(1, len(self._fds[idx].accept_queue)):
                    self._fds[idx].accept_queue[i - 1] = self._fds[
                        idx
                    ].accept_queue[i]
                _ = self._fds[idx].accept_queue.pop()
                var delay = self._sample_delay()
                self._schedule_event(op, delay, accepted, 0)
            else:
                self._fds[idx].accept_waiters.append(op)
            return
        var delay = self._sample_delay()
        self._schedule_event(op, delay, Int32(100), 0)

    def submit_recv(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
        length: Int,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.RECV
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1

        if self.rng.chance_pct(self.faults.enobufs_pct):
            var delay = self._sample_delay()
            self._schedule_event(op, delay, IoError.NO_BUFS.code, 0)
            return

        var idx = Int(fd)
        if idx >= 0 and idx < len(self._fds) and self._fds[idx].kind == 1:
            if self._fds[idx].closed:
                var delay = self._sample_delay()
                self._schedule_event(op, delay, IoError.BADF.code, 0)
                return
            var avail = len(self._fds[idx].rx_buf)
            if avail == 0:
                if self._fds[idx].peer_closed:
                    var delay = self._sample_delay()
                    self._schedule_event(op, delay, 0, 0)
                    return
                self._fds[idx].recv_waiters.append(
                    _SimRecvWaiter(op, buf, length)
                )
                return
            var n = self._apply_short_len(length if length <= avail else avail)
            for i in range(n):
                buf[unsafe_offset=i] = self._fds[idx].rx_buf[i]
            if n > 0:
                var rem = avail - n
                for i in range(rem):
                    self._fds[idx].rx_buf[i] = self._fds[idx].rx_buf[n + i]
                for _ in range(n):
                    _ = self._fds[idx].rx_buf.pop()
            var delay = self._sample_delay()
            self._schedule_event(op, delay, Int32(n), 0)
            return

        var actual = self._apply_short_len(length)
        for i in range(actual):
            buf[unsafe_offset=i] = UInt8((i + Int(fd)) & 0xFF)
        var delay = self._sample_delay()
        self._schedule_event(op, delay, Int32(actual), 0)

    def submit_recv_buffered(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Int32,
        bgid: UInt16,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.RECV_BUFFERED
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1

        if self.rng.chance_pct(self.faults.enobufs_pct):
            var delay = self._sample_delay()
            self._schedule_event(op, delay, IoError.NO_BUFS.code, 0)
            return

        var idx = Int(fd)
        if idx >= 0 and idx < len(self._fds) and self._fds[idx].kind == 1:
            if self._fds[idx].closed:
                var delay = self._sample_delay()
                self._schedule_event(op, delay, IoError.BADF.code, 0)
                return
            if len(self._fds[idx].rx_buf) == 0:
                if self._fds[idx].peer_closed:
                    var delay = self._sample_delay()
                    self._schedule_event(op, delay, 0, 0)
                    return
                self._fds[idx].recv_buf_waiters.append(
                    _SimRecvBufWaiter(op, bgid)
                )
                return
            self._complete_recv_buffered_from_rx(idx, op, bgid)
            return

        var bid_opt = self._alloc_bid()
        guard case .some(bid) = bid_opt else:
            var delay = self._sample_delay()
            self._schedule_event(op, delay, IoError.NO_BUFS.code, 0)
            return

        var dst = self.buf_ptr(bid)
        var actual = self._apply_short_len(64)
        for i in range(actual):
            dst[unsafe_offset=i] = UInt8((i + Int(bid)) & 0xFF)
        if actual <= 0:
            self._buf_in_pool[Int(bid)] = True
            self.kernel_done[Int(bid)] = True
            var delay = self._sample_delay()
            self._schedule_event(op, delay, Int32(actual), 0)
            return

        var inc_more = self.rng.chance_pct(self.faults.buf_inc_pct)
        self.kernel_done[Int(bid)] = not inc_more

        var flags = IORING_CQE_F_BUFFER | (
            UInt32(bid) << IORING_CQE_BUFFER_SHIFT
        )
        if inc_more:
            flags |= IORING_CQE_F_BUF_MORE
        var delay = self._sample_delay()
        self._schedule_event(
            op,
            delay,
            Int32(actual),
            flags,
            is_notif=False,
            bid=bid,
            has_bid=True,
            inc_more=inc_more,
        )

    def submit_send(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, MutUntrackedOrigin],
        length: Int,
        mut worker: WorkerHandle,
    ):
        var is_zc = (
            op[].op_kind == OpKind.SEND_ZC
            or length >= self.config.send_zc_threshold
        )
        if is_zc:
            op[].op_kind = OpKind.SEND_ZC
        else:
            op[].op_kind = OpKind.SEND
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1

        if self.rng.chance_pct(self.faults.enobufs_pct):
            var delay = self._sample_delay()
            self._schedule_event(op, delay, IoError.NO_BUFS.code, 0)
            return

        var sent = self._apply_short_len(length)
        var idx = Int(fd)
        if idx >= 0 and idx < len(self._fds) and self._fds[idx].kind == 1:
            if self._fds[idx].closed:
                var delay = self._sample_delay()
                self._schedule_event(op, delay, IoError.BADF.code, 0)
                return
            if self._fds[idx].peer_closed:
                var delay = self._sample_delay()
                self._schedule_event(op, delay, IoError.PIPE.code, 0)
                return
            var peer = Int(self._fds[idx].peer_fd)
            if peer >= 0 and peer < len(self._fds):
                for i in range(sent):
                    self._fds[peer].rx_buf.append(buf[unsafe_offset=i])
                self._drain_recv_waiters(peer)

        var delay = self._sample_delay()
        if is_zc and (
            self.faults.delayed_notif_pct == 0
            or self.rng.chance_pct(self.faults.delayed_notif_pct)
        ):
            # Two-phase SEND_ZC completion: CQE_F_MORE followed later by CQE_F_NOTIF.
            self._schedule_event(op, delay, Int32(sent), IORING_CQE_F_MORE)
            var notif_delay = (
                delay + UInt64(10_000) + self.rng.next_bound(50_000)
            )
            self._schedule_event(
                op, notif_delay, 0, IORING_CQE_F_NOTIF, is_notif=True
            )
        else:
            self._schedule_event(op, delay, Int32(sent), 0)

    def submit_connect(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Int32,
        addr_ptr: ImmOpaquePointer[MutUntrackedOrigin],
        addr_len: UInt32,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.CONNECT
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        var delay = self._sample_delay()
        self._schedule_event(op, delay, 0, 0)

    def submit_file_read(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
        length: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.READ_AT
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        var idx = Int(fd)
        var actual = 0
        if idx >= 0 and idx < len(self._fds) and self._fds[idx].kind == 3:
            var off = Int(offset)
            var vidx = self._fds[idx].vfile_idx
            if vidx >= 0 and vidx < len(self._vfiles):
                var fsize = len(self._vfiles[vidx].data)
                if off >= 0 and off < fsize:
                    var avail = fsize - off
                    var want = self._apply_short_len(length)
                    actual = want if want <= avail else avail
                    for i in range(actual):
                        buf[unsafe_offset=i] = self._vfiles[vidx].data[off + i]
            else:
                var fsize = len(self._fds[idx].disk_buf)
                if off >= 0 and off < fsize:
                    var avail = fsize - off
                    var want = self._apply_short_len(length)
                    actual = want if want <= avail else avail
                    for i in range(actual):
                        buf[unsafe_offset=i] = self._fds[idx].disk_buf[off + i]
        else:
            actual = self._apply_short_len(length)
            for i in range(actual):
                buf[unsafe_offset=i] = UInt8((i + Int(offset)) & 0xFF)
        var delay = self._sample_delay()
        self._schedule_event(op, delay, Int32(actual), 0)

    def submit_file_write(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, MutUntrackedOrigin],
        length: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.WRITE_AT
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        var written = self._apply_short_len(length)
        var idx = Int(fd)
        if idx >= 0 and idx < len(self._fds) and self._fds[idx].kind == 3:
            var off = Int(offset)
            if off < 0:
                off = 0
            var needed = off + written
            var vidx = self._fds[idx].vfile_idx
            if vidx >= 0 and vidx < len(self._vfiles):
                if needed > len(self._vfiles[vidx].data):
                    self._vfiles[vidx].data.resize(needed, UInt8(0))
                for i in range(written):
                    self._vfiles[vidx].data[off + i] = buf[unsafe_offset=i]
            else:
                if needed > len(self._fds[idx].disk_buf):
                    self._fds[idx].disk_buf.resize(needed, UInt8(0))
                for i in range(written):
                    self._fds[idx].disk_buf[off + i] = buf[unsafe_offset=i]
        var delay = self._sample_delay()
        self._schedule_event(op, delay, Int32(written), 0)

    def submit_fsync(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Int32,
        full_sync: Bool,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.FSYNC
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        var delay = self._sample_delay()
        self._schedule_event(op, delay, 0, 0)

    def submit_close(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Int32,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.CLOSE
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        self.close_fd(fd)
        var delay = self._sample_delay()
        self._schedule_event(op, delay, 0, 0)

    # ===-------------------------------------------------------------------===#
    # AsyncCancelSink: submit_cancel, harvest_completions, poll_and_wait
    # ===-------------------------------------------------------------------===#

    def submit_cancel(
        mut self, target_op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
    ):
        """Injects `ASYNC_CANCEL` (with optional `cancel_race_pct` completion race).
        """
        var target_addr = UInt(Int(target_op))
        var raced_completion = self.rng.chance_pct(self.faults.cancel_race_pct)

        var i = len(self._pending) - 1
        while i >= 0:
            if UInt(Int(self._pending[i].op)) == target_addr:
                if self._pending[i].is_notif:
                    # Never suppress CQE_F_NOTIF; speed up delivery so drain completes.
                    self._pending[i].deliver_at_ns = self.virtual_now_ns
                elif not raced_completion:
                    # Cancel succeeds: replace non-notif event with -ECANCELED, and
                    # drop any paired pending CQE_F_NOTIF since op never started DMA.
                    self._pending[i].res = IoError.CANCELED.code
                    self._pending[i].flags = 0
                    self._pending[i].deliver_at_ns = self.virtual_now_ns
                    if self._pending[i].has_bid:
                        var b = Int(self._pending[i].bid) % SIM_BUF_COUNT
                        self.kernel_done[b] = True
                        self._buf_in_pool[b] = True
                        self._pending[i].has_bid = False
                        self._pending[i].inc_more = False
                    # Remove any paired is_notif for same op if op was canceled pre-DMA
                    var j = len(self._pending) - 1
                    while j >= 0:
                        if (
                            j != i
                            and UInt(Int(self._pending[j].op)) == target_addr
                            and self._pending[j].is_notif
                        ):
                            var last = len(self._pending) - 1
                            if j != last:
                                self._pending[j] = self._pending[last].copy()
                            _ = self._pending.pop()
                            if j < i:
                                i -= 1
                        j -= 1
                else:
                    # Cancel raced and lost: deliver original completion immediately.
                    self._pending[i].deliver_at_ns = self.virtual_now_ns
            i -= 1

        # Also cancel parked waiters on virtual sockets/listeners immediately.
        for fidx in range(len(self._fds)):
            var rj = len(self._fds[fidx].recv_waiters) - 1
            while rj >= 0:
                if (
                    UInt(Int(self._fds[fidx].recv_waiters[rj].op))
                    == target_addr
                ):
                    var w = self._fds[fidx].recv_waiters[rj].copy()
                    for k in range(rj + 1, len(self._fds[fidx].recv_waiters)):
                        self._fds[fidx].recv_waiters[k - 1] = (
                            self._fds[fidx].recv_waiters[k].copy()
                        )
                    _ = self._fds[fidx].recv_waiters.pop()
                    self._schedule_event(
                        w.op, UInt64(0), IoError.CANCELED.code, 0
                    )
                rj -= 1

            var bj = len(self._fds[fidx].recv_buf_waiters) - 1
            while bj >= 0:
                if (
                    UInt(Int(self._fds[fidx].recv_buf_waiters[bj].op))
                    == target_addr
                ):
                    var w = self._fds[fidx].recv_buf_waiters[bj].copy()
                    for k in range(
                        bj + 1, len(self._fds[fidx].recv_buf_waiters)
                    ):
                        self._fds[fidx].recv_buf_waiters[k - 1] = (
                            self._fds[fidx].recv_buf_waiters[k].copy()
                        )
                    _ = self._fds[fidx].recv_buf_waiters.pop()
                    self._schedule_event(
                        w.op, UInt64(0), IoError.CANCELED.code, 0
                    )
                bj -= 1

            var aj = len(self._fds[fidx].accept_waiters) - 1
            while aj >= 0:
                if UInt(Int(self._fds[fidx].accept_waiters[aj])) == target_addr:
                    var aop = self._fds[fidx].accept_waiters[aj]
                    for k in range(aj + 1, len(self._fds[fidx].accept_waiters)):
                        self._fds[fidx].accept_waiters[k - 1] = self._fds[
                            fidx
                        ].accept_waiters[k]
                    _ = self._fds[fidx].accept_waiters.pop()
                    self._schedule_event(
                        aop, UInt64(0), IoError.CANCELED.code, 0
                    )
                aj -= 1

    def harvest_completions(
        mut self, max_events: Int, mut worker: WorkerHandle
    ) -> Int:
        """Dispatches up to `max_events` due completions (`deliver_at_ns <= virtual_now_ns`).
        """
        var dispatched = 0
        while dispatched < max_events:
            var best_idx = -1
            var best_time: UInt64 = 0
            var best_seq: UInt64 = 0
            for i in range(len(self._pending)):
                var ev = self._pending[i].copy()
                if ev.deliver_at_ns <= self.virtual_now_ns:
                    if (
                        best_idx < 0
                        or ev.deliver_at_ns < best_time
                        or (ev.deliver_at_ns == best_time and ev.seq < best_seq)
                    ):
                        best_idx = i
                        best_time = ev.deliver_at_ns
                        best_seq = ev.seq

            if best_idx < 0:
                break

            var ev = self._pending[best_idx].copy()
            var last = len(self._pending) - 1
            if best_idx != last:
                self._pending[best_idx] = self._pending[last].copy()
            _ = self._pending.pop()

            if (
                ev.has_bid
                and ev.res > 0
                and (ev.flags & IORING_CQE_F_BUFFER) != 0
            ):
                var b = Int(ev.bid) % SIM_BUF_COUNT
                self.active_leases[b] += 1
                self.allocated_slabs += 1
                if ev.inc_more:
                    self.mark_kernel_done(ev.bid)
            run_or_defer(worker, ev.op, ev.res, ev.flags)
            dispatched += 1

        return dispatched

    def poll_and_wait(
        mut self, timeout_ns: Optional[UInt64], mut worker: WorkerHandle
    ) -> Int:
        """Advances virtual clock deterministically to next due event (within `timeout_ns`).
        """
        var harvested = self.harvest_completions(64, worker)
        if harvested > 0:
            return harvested

        if len(self._pending) == 0:
            if case .some(tmo) = timeout_ns:
                self.virtual_now_ns += tmo
            return 0

        var earliest = self._pending[0].deliver_at_ns
        for i in range(1, len(self._pending)):
            if self._pending[i].deliver_at_ns < earliest:
                earliest = self._pending[i].deliver_at_ns

        if case .some(tmo) = timeout_ns:
            var limit = self.virtual_now_ns + tmo
            if earliest > limit:
                self.virtual_now_ns = limit
                return 0

        if earliest > self.virtual_now_ns:
            self.virtual_now_ns = earliest
        return self.harvest_completions(64, worker)
