"""TigerBeetle-style Deterministic Simulation Testing (DST) `SimProactor`, `SimWorld`, Chaos & Shrinker.

Supports:
  - Seeded deterministic `Xoshiro256StarStar` PRNG + virtual monotonic clock
  - Independent virtual `WallClock` supporting NTP skews and backward jumps (`6.3`)
  - Virtual TCP, virtual UDP (`kind=4` with loss/dup/reorder + connected UDP),
    virtual `AF_UNIX` (`kind=5`/`6`), virtual pipes (`kind=7`), and virtual signals (`6.3`)
  - Network chaos: directional partitions, blackholes, TCP resets (`reset_pct`),
    connect failures (`connect_fail_pct`), bounded `rx_buf_cap` backpressure, and
    bimodal tail-latency spikes (`tail_spike_pct`/`tail_spike_max_ns`) (`12.2`)
  - Crash-consistent storage: split `durable_data` + `dirty_data` page cache,
    `submit_fsync` durability barrier, `simulate_power_loss` / `crash_and_recover`
    torn-sector faults, and `ENOSPC`/`EIO` injection (`12.2`)
  - 64-entry zero-allocation `SimFlightRecorder`, `PERNO_DST_SEED` /
    `PERNO_DST_FAULT_MASK` replay, `SimFaultConfig.swarm(seed)`, and
    delta-debugging shrinkers (`shrink_fault_sequence`, `shrink_fault_mask`) (`12.3`)
  - Multi-shard single-threaded deterministic `SimWorld` (`SimCluster`) (`12.1`)
"""

from std.atomic import Atomic
from std.collections import Array, List
from std.ffi import c_int, c_uint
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
from std.os import getenv
from std.sys import CompilationTarget, size_of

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
    FAULT_ALL,
    FAULT_BUF_INC,
    FAULT_CANCEL_RACE,
    FAULT_CONNECT_FAIL,
    FAULT_DELAYED_NOTIF,
    FAULT_DNS,
    FAULT_EIO,
    FAULT_ENOBUFS,
    FAULT_ENOSPC,
    FAULT_REORDER,
    FAULT_RESET,
    FAULT_SCHED_SHUFFLE,
    FAULT_SHORT_IO,
    FAULT_TAIL_SPIKE,
    FAULT_UDP_DUP,
    FAULT_UDP_LOSS,
    BlockingWorkFn,
    KernelCaps,
    Proactor,
    ProactorConfig,
    ProactorFileStat,
    ProactorStatBuf,
    SimFaultConfig,
)
from perno.sys.linux_uring import (
    IORING_CQE_BUFFER_SHIFT,
    IORING_CQE_F_BUFFER,
    IORING_CQE_F_BUF_MORE,
    IORING_CQE_F_MORE,
    IORING_CQE_F_NOTIF,
)
from perno.sys.posix import AT_FDCWD, S_IFDIR, S_IFLNK, S_IFMT, S_IFREG
from perno.sys.socket import (
    AF_INET,
    AF_INET6,
    AF_UNSPEC,
    MSG_DONTWAIT,
    O_CREAT,
    O_DIRECTORY,
    O_EXCL,
    O_NOFOLLOW,
    O_TRUNC,
    POLLIN,
    POLLOUT,
    iovec,
    make_sockaddr_in6,
    make_sockaddr_in_ipv4,
    msghdr,
    msghdr_linux,
    msghdr_macos,
    ntohl,
    ntohs,
    sockaddr_in,
    sockaddr_in6,
    sockaddr_in6_linux,
    sockaddr_in6_macos,
    sockaddr_in_linux,
    sockaddr_in_macos,
    sockaddr_storage,
    sockaddr_storage_family,
)


comptime SIM_DEFAULT_BUF_COUNT: Int = 256
comptime SIM_DEFAULT_BUF_SIZE: Int = 4096
comptime SIM_FLIGHT_RING_CAP: Int = 64
comptime SIM_DEFAULT_WALL_EPOCH_NS: Int64 = 1_700_000_000_000_000_000

# POSIX ENOSPC (-28), ENOTDIR (-20), EISDIR (-21), ENOTEMPTY (-66 macOS / -39 Linux).
comptime SIM_ERR_NOSPC = IoError(Int32(-28))
comptime _SIM_ERR_NOTDIR = IoError(Int32(-20))
comptime _SIM_ERR_ISDIR = IoError(Int32(-21))
comptime _SIM_ERR_NOTEMPTY = IoError(
    Int32(-66 if CompilationTarget.is_macos() else -39)
)

# Flight recorder event kind codes.
comptime FLIGHT_SEND: UInt8 = 1
comptime FLIGHT_RECV: UInt8 = 2
comptime FLIGHT_SEND_TO: UInt8 = 3
comptime FLIGHT_RECV_FROM: UInt8 = 4
comptime FLIGHT_CONNECT: UInt8 = 5
comptime FLIGHT_ACCEPT: UInt8 = 6
comptime FLIGHT_FREAD: UInt8 = 7
comptime FLIGHT_FWRITE: UInt8 = 8
comptime FLIGHT_FSYNC: UInt8 = 9
comptime FLIGHT_CLOSE: UInt8 = 10
comptime FLIGHT_CANCEL: UInt8 = 11
comptime FLIGHT_FAULT: UInt8 = 12
comptime FLIGHT_PARTITION: UInt8 = 13
comptime FLIGHT_POWER_LOSS: UInt8 = 14
comptime FLIGHT_SIGNAL: UInt8 = 15
comptime FLIGHT_WALL_JUMP: UInt8 = 16
comptime FLIGHT_DELIVER: UInt8 = 17

# Virtual FD kind tags.
comptime _SIM_FD_CLOSED: UInt8 = 0
comptime _SIM_FD_TCP: UInt8 = 1
comptime _SIM_FD_TCP_LISTENER: UInt8 = 2
comptime _SIM_FD_FILE: UInt8 = 3
comptime _SIM_FD_UDP: UInt8 = 4
comptime _SIM_FD_UNIX_LISTENER: UInt8 = 5
comptime _SIM_FD_UNIX_STREAM: UInt8 = 6
comptime _SIM_FD_PIPE: UInt8 = 7


@inline(.always)
def _is_stream_kind(k: UInt8) -> Bool:
    return k == _SIM_FD_TCP or k == _SIM_FD_UNIX_STREAM


@inline(.always)
def _is_listener_kind(k: UInt8) -> Bool:
    return k == _SIM_FD_TCP_LISTENER or k == _SIM_FD_UNIX_LISTENER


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


def _parse_u64_env(raw: String, fallback: UInt64) -> UInt64:
    """Parses decimal or `0x`-prefixed hex `UInt64` from an env-var string."""
    var bytes = raw.as_bytes()
    var n = len(bytes)
    if n == 0:
        return fallback
    var start = 0
    var base: UInt64 = 10
    if (
        n >= 2
        and bytes[0] == UInt8(ord("0"))
        and (bytes[1] == UInt8(ord("x")) or bytes[1] == UInt8(ord("X")))
    ):
        base = 16
        start = 2
    if start >= n:
        return fallback
    var acc: UInt64 = 0
    for i in range(start, n):
        var ch = bytes[i]
        var d: Int
        if ch >= UInt8(ord("0")) and ch <= UInt8(ord("9")):
            d = Int(ch - UInt8(ord("0")))
        elif base == 16 and ch >= UInt8(ord("a")) and ch <= UInt8(ord("f")):
            d = 10 + Int(ch - UInt8(ord("a")))
        elif base == 16 and ch >= UInt8(ord("A")) and ch <= UInt8(ord("F")):
            d = 10 + Int(ch - UInt8(ord("A")))
        else:
            return fallback
        acc = acc * base + UInt64(d)
    return acc


def read_dst_seed(default_seed: UInt64 = 0x9E3779B97F4A7C15) -> UInt64:
    """Reads `PERNO_DST_SEED` (decimal or `0x` hex) or returns `default_seed`.
    """
    var env_val = getenv("PERNO_DST_SEED")
    if env_val.byte_length() == 0:
        return default_seed
    return _parse_u64_env(env_val, default_seed)


def read_dst_fault_mask(default_mask: UInt32 = FAULT_ALL) -> UInt32:
    """Reads `PERNO_DST_FAULT_MASK` (decimal or `0x` hex) or returns `default_mask`.
    """
    var env_val = getenv("PERNO_DST_FAULT_MASK")
    if env_val.byte_length() == 0:
        return default_mask
    return UInt32(_parse_u64_env(env_val, UInt64(default_mask)) & 0xFFFF_FFFF)


def _format_hex_u32(val: UInt32) -> String:
    var hex_chars = "0123456789abcdef".as_bytes()
    var out = String("0x")
    var started = False
    for shift_idx in range(8):
        var shift = UInt32((7 - shift_idx) * 4)
        var nib = Int((val >> shift) & UInt32(0xF))
        if nib != 0 or started or shift_idx == 7:
            started = True
            out += chr(Int(hex_chars[nib]))
    return out^


def _flight_kind_name(k: UInt8) -> String:
    if k == FLIGHT_SEND:
        return String("SEND")
    if k == FLIGHT_RECV:
        return String("RECV")
    if k == FLIGHT_SEND_TO:
        return String("SEND_TO")
    if k == FLIGHT_RECV_FROM:
        return String("RECV_FROM")
    if k == FLIGHT_CONNECT:
        return String("CONNECT")
    if k == FLIGHT_ACCEPT:
        return String("ACCEPT")
    if k == FLIGHT_FREAD:
        return String("FREAD")
    if k == FLIGHT_FWRITE:
        return String("FWRITE")
    if k == FLIGHT_FSYNC:
        return String("FSYNC")
    if k == FLIGHT_CLOSE:
        return String("CLOSE")
    if k == FLIGHT_CANCEL:
        return String("CANCEL")
    if k == FLIGHT_FAULT:
        return String("FAULT")
    if k == FLIGHT_PARTITION:
        return String("PARTITION")
    if k == FLIGHT_POWER_LOSS:
        return String("POWER_LOSS")
    if k == FLIGHT_SIGNAL:
        return String("SIGNAL")
    if k == FLIGHT_WALL_JUMP:
        return String("WALL_JUMP")
    if k == FLIGHT_DELIVER:
        return String("DELIVER")
    return String("OP")


# ===-----------------------------------------------------------------------===#
# `msghdr` Platform Helpers for Virtual UDP
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _sim_msghdr_take_dontwait(
    msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin]
) -> Bool:
    """Checks & clears `MSG_DONTWAIT` on `msg[].msg_flags` for non-blocking simulated UDP poll.
    """
    comptime if CompilationTarget.is_macos():
        var m = msg.unsafe_bitcast[msghdr_macos]()
        var dontwait = (m[].msg_flags & MSG_DONTWAIT) != 0
        m[].msg_flags = 0
        return dontwait
    else:
        var m = msg.unsafe_bitcast[msghdr_linux]()
        var dontwait = (m[].msg_flags & MSG_DONTWAIT) != 0
        m[].msg_flags = 0
        return dontwait


@inline(.always)
def _sim_msghdr_iov_buf_len(
    msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin]
) -> Tuple[Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]], Int]:
    comptime if CompilationTarget.is_macos():
        var m = msg.unsafe_bitcast[msghdr_macos]()
        if Int(m[].msg_iovlen) <= 0:
            return (None, 0)
        if case .some(iov_ptr) = m[].msg_iov:
            return (iov_ptr[].iov_base, Int(iov_ptr[].iov_len))
        return (None, 0)
    else:
        var m = msg.unsafe_bitcast[msghdr_linux]()
        if Int(m[].msg_iovlen) <= 0:
            return (None, 0)
        if case .some(iov_ptr) = m[].msg_iov:
            return (iov_ptr[].iov_base, Int(iov_ptr[].iov_len))
        return (None, 0)


@inline(.always)
def _sim_sockaddr_ipv4_port(
    addr_ptr: ImmOpaquePointer[ImmUnsafeUntrackedOrigin], addr_len: UInt32
) -> Tuple[UInt32, UInt16]:
    if Int(addr_len) >= size_of[sockaddr_in6]():
        var sa_fam = sockaddr_storage_family(
            addr_ptr.unsafe_bitcast[sockaddr_storage]()[]
        )
        if sa_fam == AF_INET6:
            comptime if CompilationTarget.is_macos():
                ref sin6 = addr_ptr.unsafe_bitcast[sockaddr_in6_macos]()[]
                return (UInt32(0x7F000001), ntohs(sin6.sin6_port))
            else:
                ref sin6 = addr_ptr.unsafe_bitcast[sockaddr_in6_linux]()[]
                return (UInt32(0x7F000001), ntohs(sin6.sin6_port))
    if Int(addr_len) < size_of[sockaddr_in]():
        return (UInt32(0x7F000001), UInt16(0))
    comptime if CompilationTarget.is_macos():
        ref sin = addr_ptr.unsafe_bitcast[sockaddr_in_macos]()[]
        return (ntohl(sin.sin_addr.s_addr), ntohs(sin.sin_port))
    else:
        ref sin = addr_ptr.unsafe_bitcast[sockaddr_in_linux]()[]
        return (ntohl(sin.sin_addr.s_addr), ntohs(sin.sin_port))


@inline(.always)
def _sim_msghdr_dst_ipv4_port(
    msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin]
) -> Tuple[UInt32, UInt16]:
    comptime if CompilationTarget.is_macos():
        var m = msg.unsafe_bitcast[msghdr_macos]()
        if case .some(np) = m[].msg_name:
            return _sim_sockaddr_ipv4_port(
                np.unsafe_mut_cast[False]().unsafe_origin_cast[
                    ImmUnsafeUntrackedOrigin
                ](),
                UInt32(m[].msg_namelen),
            )
        return (UInt32(0x7F000001), UInt16(0))
    else:
        var m = msg.unsafe_bitcast[msghdr_linux]()
        if case .some(np) = m[].msg_name:
            return _sim_sockaddr_ipv4_port(
                np.unsafe_mut_cast[False]().unsafe_origin_cast[
                    ImmUnsafeUntrackedOrigin
                ](),
                UInt32(m[].msg_namelen),
            )
        return (UInt32(0x7F000001), UInt16(0))


@inline(.always)
def _sim_msghdr_write_src_ipv4(
    msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
    src_ip: UInt32,
    src_port: UInt16,
):
    var sa = make_sockaddr_in_ipv4(src_ip, src_port)
    comptime if CompilationTarget.is_macos():
        var m = msg.unsafe_bitcast[msghdr_macos]()
        if case .some(np) = m[].msg_name:
            if Int(m[].msg_namelen) >= size_of[sockaddr_in]():
                np.unsafe_bitcast[sockaddr_in]().unsafe_write(sa^)
                m[].msg_namelen = c_uint(size_of[sockaddr_in]())
    else:
        var m = msg.unsafe_bitcast[msghdr_linux]()
        if case .some(np) = m[].msg_name:
            if Int(m[].msg_namelen) >= size_of[sockaddr_in]():
                np.unsafe_bitcast[sockaddr_in]().unsafe_write(sa^)
                m[].msg_namelen = c_uint(size_of[sockaddr_in]())


@inline(.always)
def _sim_msghdr_write_src(
    msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
    is_ipv6: Bool,
    src_ip: UInt32,
    src_port: UInt16,
):
    if not is_ipv6:
        _sim_msghdr_write_src_ipv4(msg, src_ip, src_port)
        return
    var lo6 = Array[UInt8, 16](fill=UInt8(0))
    lo6[15] = UInt8(1)
    var sa6 = make_sockaddr_in6(lo6, src_port)
    comptime if CompilationTarget.is_macos():
        var m = msg.unsafe_bitcast[msghdr_macos]()
        if case .some(np) = m[].msg_name:
            if Int(m[].msg_namelen) >= size_of[sockaddr_in6]():
                np.unsafe_bitcast[sockaddr_in6]().unsafe_write(sa6^)
                m[].msg_namelen = c_uint(size_of[sockaddr_in6]())
    else:
        var m = msg.unsafe_bitcast[msghdr_linux]()
        if case .some(np) = m[].msg_name:
            if Int(m[].msg_namelen) >= size_of[sockaddr_in6]():
                np.unsafe_bitcast[sockaddr_in6]().unsafe_write(sa6^)
                m[].msg_namelen = c_uint(size_of[sockaddr_in6]())


# ===-----------------------------------------------------------------------===#
# PRNG & 64-Entry Zero-Alloc Flight Recorder (`12.3`)
# ===-----------------------------------------------------------------------===#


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
struct SimFlightEntry(Defaultable, TrivialRegisterPassable):
    """Compact fixed-size flight-recorder entry (zero heap allocation)."""

    var seq: UInt64
    var time_ns: UInt64
    var kind: UInt8
    var _pad0: UInt8
    var _pad1: UInt16
    var fd: Int32
    var arg: Int32
    var flags: UInt32

    def __init__(out self):
        self.seq = 0
        self.time_ns = 0
        self.kind = 0
        self._pad0 = 0
        self._pad1 = 0
        self.fd = -1
        self.arg = 0
        self.flags = 0


struct SimFlightRecorder(Copyable, Movable):
    """Zero-allocation 64-entry circular flight recorder for DST failure replay.
    """

    var _ring: Array[SimFlightEntry, SIM_FLIGHT_RING_CAP]
    var _head: Int
    var _count: Int
    var _total: UInt64

    def __init__(out self):
        self._ring = Array[SimFlightEntry, SIM_FLIGHT_RING_CAP](
            fill=SimFlightEntry()
        )
        self._head = 0
        self._count = 0
        self._total = 0

    @inline(.always)
    def record(
        mut self,
        time_ns: UInt64,
        kind: UInt8,
        fd: Int32,
        arg: Int32,
        flags: UInt32 = 0,
    ):
        self._total += 1
        self._ring[self._head] = SimFlightEntry(
            seq=self._total,
            time_ns=time_ns,
            kind=kind,
            _pad0=0,
            _pad1=0,
            fd=fd,
            arg=arg,
            flags=flags,
        )
        self._head = (self._head + 1) % SIM_FLIGHT_RING_CAP
        if self._count < SIM_FLIGHT_RING_CAP:
            self._count += 1

    @inline(.always)
    def __len__(self) -> Int:
        return self._count

    @inline(.always)
    def total_recorded(self) -> UInt64:
        return self._total

    def clear(mut self):
        self._head = 0
        self._count = 0
        self._total = 0

    def entry_at(self, chronological_idx: Int) -> SimFlightEntry:
        """Returns the `chronological_idx`-th oldest retained entry (`0..len()-1`).
        """
        if chronological_idx < 0 or chronological_idx >= self._count:
            return SimFlightEntry()
        var start = (
            self._head - self._count + SIM_FLIGHT_RING_CAP
        ) % SIM_FLIGHT_RING_CAP
        return self._ring[(start + chronological_idx) % SIM_FLIGHT_RING_CAP]

    def format_reproducer(
        self, seed: UInt64, fault_mask: UInt32, max_entries: Int = 16
    ) -> String:
        """Formats copy-pasteable `PERNO_DST_SEED=... PERNO_DST_FAULT_MASK=...` + recent trace.
        """
        var mask_hex = _format_hex_u32(fault_mask)
        var out = String(
            t"REPRO: PERNO_DST_SEED={seed} PERNO_DST_FAULT_MASK={mask_hex}"
            t" (events={self._total})\n"
        )
        var show = self._count if self._count < max_entries else max_entries
        var start = self._count - show
        for i in range(start, self._count):
            var e = self.entry_at(i)
            var name = _flight_kind_name(e.kind)
            out += String(
                t"  #{e.seq} @{e.time_ns}ns {name} fd={e.fd} arg={e.arg}"
                t" flags={e.flags}\n"
            )
        return out^


# ===-----------------------------------------------------------------------===#
# Delta-Debugging Shrinkers (`12.3`)
# ===-----------------------------------------------------------------------===#


def shrink_fault_sequence[
    F: def(Span[UInt32, _]) -> Bool
](events: List[UInt32], pred: F) -> List[UInt32]:
    """Zeller `ddmin` delta-debugging shrinker returning a 1-minimal failing fault trace.

    `pred` returns `True` iff the candidate fault subsequence still reproduces
    the bug.
    """
    var cur = events.copy()
    if len(cur) <= 1 or not pred(Span(cur)):
        return cur^

    var n = 2
    while len(cur) >= 2:
        var cur_len = len(cur)
        var chunk = (cur_len + n - 1) // n
        var reduced = False

        # First try individual chunks.
        for i in range(n):
            var lo = i * chunk
            if lo >= cur_len:
                break
            var hi = lo + chunk
            if hi > cur_len:
                hi = cur_len
            if hi - lo == cur_len:
                continue
            var sub = List[UInt32](capacity=hi - lo)
            for k in range(lo, hi):
                sub.append(cur[k])
            if len(sub) > 0 and pred(Span(sub)):
                cur = sub^
                n = 2
                reduced = True
                break
        if reduced:
            continue

        # Then try complements (removing one chunk at a time).
        for i in range(n):
            var lo = i * chunk
            if lo >= cur_len:
                break
            var hi = lo + chunk
            if hi > cur_len:
                hi = cur_len
            var comp = List[UInt32](capacity=cur_len - (hi - lo))
            for k in range(0, lo):
                comp.append(cur[k])
            for k in range(hi, cur_len):
                comp.append(cur[k])
            if len(comp) > 0 and pred(Span(comp)):
                cur = comp^
                n = n - 1 if n > 2 else 2
                reduced = True
                break

        if not reduced:
            if n >= cur_len:
                break
            n = n * 2 if n * 2 < cur_len else cur_len

    return cur^


def shrink_fault_mask[F: def(UInt32) -> Bool](mask: UInt32, pred: F) -> UInt32:
    """Finds a 1-minimal `SimFaultConfig.fault_mask` subset still triggering `pred`.
    """
    var cur = mask
    if cur == 0 or not pred(cur):
        return cur
    for bit in range(32):
        var b = UInt32(1) << UInt32(bit)
        if (cur & b) != 0:
            var cand = cur & ~b
            if pred(cand):
                cur = cand
    return cur


# ===-----------------------------------------------------------------------===#
# Virtual Network, Storage & Event Queues
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _SimEvent(Copyable, Movable):
    var op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    var deliver_at_ns: UInt64
    var res: Int32
    var flags: UInt32
    var is_notif: Bool
    var bid: UInt16
    var has_bid: Bool
    var inc_more: Bool
    var seq: UInt64


struct _SimRecvWaiter(Copyable, Movable):
    var op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    var buf: Optional[MutPointer[UInt8, MutUnsafeUntrackedOrigin]]
    var iov: Optional[MutPointer[iovec, MutUnsafeUntrackedOrigin]]
    var length: Int
    var is_iov: Bool

    def __init__(
        out self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
    ):
        self.op = op
        self.buf = Optional(buf)
        self.iov = None
        self.length = length
        self.is_iov = False

    def __init__(
        out self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        iov: MutPointer[iovec, MutUnsafeUntrackedOrigin],
        iovcnt: Int,
    ):
        self.op = op
        self.buf = None
        self.iov = Optional(iov)
        self.length = iovcnt
        self.is_iov = True


@fieldwise_init
struct _SimRecvBufWaiter(Copyable, Movable):
    var op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    var bgid: UInt16


@fieldwise_init
struct _SimRecvFromWaiter(Copyable, Movable):
    var op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    var msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin]


struct _SimSendWaiter(Copyable, Movable):
    """Parked sender waiting for bounded `rx_buf_cap` space on peer socket."""

    var op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    var src_fd: Int32
    var buf: Optional[ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]]
    var iov: Optional[ImmPointer[iovec, ImmUnsafeUntrackedOrigin]]
    var length: Int
    var is_zc: Bool
    var is_iov: Bool

    def __init__(
        out self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        src_fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        length: Int,
        is_zc: Bool,
    ):
        self.op = op
        self.src_fd = src_fd
        self.buf = Optional(buf)
        self.iov = None
        self.length = length
        self.is_zc = is_zc
        self.is_iov = False

    def __init__(
        out self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        src_fd: Int32,
        iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
        iovcnt: Int,
    ):
        self.op = op
        self.src_fd = src_fd
        self.buf = None
        self.iov = Optional(iov)
        self.length = iovcnt
        self.is_zc = False
        self.is_iov = True


struct _SimDatagram(Copyable, Movable):
    var data: List[UInt8]
    var src_ip: UInt32
    var src_port: UInt16

    def __init__(
        out self,
        var data: List[UInt8],
        src_ip: UInt32 = UInt32(0x7F000001),
        src_port: UInt16 = 0,
    ):
        self.data = data^
        self.src_ip = src_ip
        self.src_port = src_port


def _sim_cstr_to_string(
    cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]
) -> String:
    var n = 0
    while cstr[unsafe_offset=n] != 0:
        n += 1
    var out = String(capacity_bytes=n)
    for i in range(n):
        out += chr(Int(cstr[unsafe_offset=i]))
    return out^


def _sim_normalize_path(path: String) -> String:
    var b = path.as_bytes()
    var end = len(b)
    while end > 1 and b[end - 1] == UInt8(ord("/")):
        end -= 1
    if end == len(b):
        return path
    var out = String(capacity_bytes=end)
    for i in range(end):
        out += chr(Int(b[i]))
    return out^


def _sim_resolve_segments(path: String) -> String:
    """Lexically resolves `.` and `..` and collapses duplicate `/` in a virtual path.
    """
    var b = path.as_bytes()
    var is_abs = len(b) > 0 and b[0] == UInt8(ord("/"))
    var parts = List[String]()
    var i = 0
    while i < len(b):
        while i < len(b) and b[i] == UInt8(ord("/")):
            i += 1
        var start = i
        while i < len(b) and b[i] != UInt8(ord("/")):
            i += 1
        var seg_len = i - start
        if seg_len == 0:
            continue
        if seg_len == 1 and b[start] == UInt8(ord(".")):
            continue
        if (
            seg_len == 2
            and b[start] == UInt8(ord("."))
            and b[start + 1] == UInt8(ord("."))
        ):
            if len(parts) > 0:
                _ = parts.pop()
            continue
        var seg = String(capacity_bytes=seg_len)
        for k in range(start, i):
            seg += chr(Int(b[k]))
        parts.append(seg^)
    if len(parts) == 0:
        return String("/") if is_abs else String(".")
    var out = String(capacity_bytes=len(b) + 1)
    if is_abs:
        out += "/"
    for idx in range(len(parts)):
        if idx > 0:
            out += "/"
        out += parts[idx]
    return out^


def _sim_join_paths(base: String, rel: String) -> String:
    var rb = rel.as_bytes()
    if len(rb) > 0 and rb[0] == UInt8(ord("/")):
        return rel
    var bb = base.as_bytes()
    if len(bb) == 0 or (len(bb) == 1 and bb[0] == UInt8(ord("/"))):
        return String("/") + rel
    return base + String("/") + rel


def _sim_has_child_prefix(path: String, dir_prefix: String) -> Bool:
    var pb = path.as_bytes()
    var db = dir_prefix.as_bytes()
    if len(pb) <= len(db):
        return False
    for i in range(len(db)):
        if pb[i] != db[i]:
            return False
    if len(db) == 1 and db[0] == UInt8(ord("/")):
        return True
    return pb[len(db)] == UInt8(ord("/"))


def _sim_direct_child_name(
    path: String, dir_prefix: String
) -> Optional[String]:
    if not _sim_has_child_prefix(path, dir_prefix):
        return None
    var pb = path.as_bytes()
    var db = dir_prefix.as_bytes()
    var start = 1 if (len(db) == 1 and db[0] == UInt8(ord("/"))) else (
        len(db) + 1
    )
    if start >= len(pb):
        return None
    for i in range(start, len(pb)):
        if pb[i] == UInt8(ord("/")):
            return None
    var child = String(capacity_bytes=len(pb) - start)
    for i in range(start, len(pb)):
        child += chr(Int(pb[i]))
    return child^


struct _SimVFile(Copyable, Movable):
    """Crash-consistent virtual disk file/directory with separate `durable_data` and `dirty_data`.
    """

    var path: String
    var durable_data: List[UInt8]
    var dirty_data: List[UInt8]
    var has_dirty: Bool
    var last_write_off: Int
    var last_write_len: Int
    var synced_count: Int
    var is_dir: Bool
    var deleted: Bool
    var mode: UInt32
    var mtime_ns: Int64
    var symlink_target: String

    def __init__(
        out self,
        path: String,
        is_dir: Bool = False,
        mode: UInt32 = 0,
        mtime_ns: Int64 = 0,
        symlink_target: String = String(""),
    ):
        self.path = path
        self.durable_data = List[UInt8]()
        self.dirty_data = List[UInt8]()
        self.has_dirty = False
        self.last_write_off = 0
        self.last_write_len = 0
        self.synced_count = 0
        self.is_dir = is_dir
        self.deleted = False
        if mode != 0:
            self.mode = mode
        elif is_dir:
            self.mode = S_IFDIR | UInt32(0o755)
        else:
            self.mode = S_IFREG | UInt32(0o644)
        self.mtime_ns = mtime_ns
        self.symlink_target = symlink_target


struct _SimFdEntry(Copyable, Movable):
    """Virtual socket, listener, disk file, UDP, Unix, or pipe descriptor."""

    var kind: UInt8
    var peer_fd: Int32
    var port: UInt16
    var family: Int32
    var connected_udp_port: UInt16
    var connected_udp_ip: UInt32
    var vfile_idx: Int
    var unix_path: String
    var rx_buf_cap: Int
    var closed: Bool
    var peer_closed: Bool
    var peer_rd_closed: Bool
    var rd_closed: Bool
    var wr_closed: Bool
    var rx_buf: List[UInt8]
    var dgram_queue: List[_SimDatagram]
    var durable_disk_buf: List[UInt8]
    var disk_buf: List[UInt8]
    var disk_has_dirty: Bool
    var disk_last_write_off: Int
    var disk_last_write_len: Int
    var accept_queue: List[Int32]
    var accept_waiters: List[
        MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    ]
    var recv_waiters: List[_SimRecvWaiter]
    var recv_buf_waiters: List[_SimRecvBufWaiter]
    var recv_from_waiters: List[_SimRecvFromWaiter]
    var send_waiters: List[_SimSendWaiter]
    var poll_read_waiters: List[
        MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    ]
    var poll_write_waiters: List[
        MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    ]
    var is_dir_fd: Bool

    def __init__(
        out self,
        kind: UInt8 = 0,
        peer_fd: Int32 = -1,
        port: UInt16 = 0,
        vfile_idx: Int = -1,
        unix_path: String = String(""),
        is_dir_fd: Bool = False,
        family: Int32 = Int32(AF_INET),
    ):
        self.kind = kind
        self.peer_fd = peer_fd
        self.port = port
        self.family = family
        self.connected_udp_port = 0
        self.connected_udp_ip = UInt32(0x7F000001)
        self.vfile_idx = vfile_idx
        self.unix_path = unix_path
        self.rx_buf_cap = 0
        self.closed = False
        self.peer_closed = False
        self.peer_rd_closed = False
        self.rd_closed = False
        self.wr_closed = False
        self.rx_buf = List[UInt8]()
        self.dgram_queue = List[_SimDatagram]()
        self.durable_disk_buf = List[UInt8]()
        self.disk_buf = List[UInt8]()
        self.disk_has_dirty = False
        self.disk_last_write_off = 0
        self.disk_last_write_len = 0
        self.accept_queue = List[Int32]()
        self.accept_waiters = List[
            MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
        ]()
        self.recv_waiters = List[_SimRecvWaiter]()
        self.recv_buf_waiters = List[_SimRecvBufWaiter]()
        self.recv_from_waiters = List[_SimRecvFromWaiter]()
        self.send_waiters = List[_SimSendWaiter]()
        self.poll_read_waiters = List[
            MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
        ]()
        self.poll_write_waiters = List[
            MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
        ]()
        self.is_dir_fd = is_dir_fd


@fieldwise_init
struct SimDnsRecord(Copyable, Defaultable, Movable):
    """Virtual DNS record entry in `SimProactor`'s deterministic DNS table (`6.3`).
    """

    var host: String
    var addrs: List[String]
    var port: UInt16
    var ttl_ns: UInt64
    var inserted_at_ns: UInt64
    var expires_at_ns: UInt64
    var lookup_count: Int

    def __init__(out self):
        self.host = String("")
        self.addrs = List[String]()
        self.port = 0
        self.ttl_ns = 0
        self.inserted_at_ns = 0
        self.expires_at_ns = 0
        self.lookup_count = 0


def _sim_parse_ipv4_host(ip: String) -> Optional[UInt32]:
    """Parses dotted-quad IPv4 string into host-order `UInt32`, or `None`."""
    var b = ip.as_bytes()
    var n = len(b)
    if n < 7 or n > 15:
        return None
    var octets: UInt32 = 0
    var octet_idx = 0
    var cur = 0
    var has_digit = False
    for i in range(n):
        var ch = b[i]
        if ch >= UInt8(ord("0")) and ch <= UInt8(ord("9")):
            cur = cur * 10 + Int(ch - UInt8(ord("0")))
            if cur > 255:
                return None
            has_digit = True
        elif ch == UInt8(ord(".")):
            if not has_digit or octet_idx >= 3:
                return None
            octets = (octets << 8) | UInt32(cur)
            octet_idx += 1
            cur = 0
            has_digit = False
        else:
            return None
    if not has_digit or octet_idx != 3:
        return None
    return (octets << 8) | UInt32(cur)


def _sim_format_ipv4_host(ip_host: UInt32) -> String:
    var a = Int((ip_host >> 24) & 0xFF)
    var b = Int((ip_host >> 16) & 0xFF)
    var c = Int((ip_host >> 8) & 0xFF)
    var d = Int(ip_host & 0xFF)
    return String(t"{a}.{b}.{c}.{d}")


def _sim_sockaddr_ipv6_bytes(
    addr_storage: sockaddr_storage,
) -> Array[UInt8, 16]:
    comptime if CompilationTarget.is_macos():
        ref sin6 = Pointer(to=addr_storage).unsafe_bitcast[
            sockaddr_in6_macos
        ]()[]
        return sin6.sin6_addr.s6_addr.copy()
    else:
        ref sin6 = Pointer(to=addr_storage).unsafe_bitcast[
            sockaddr_in6_linux
        ]()[]
        return sin6.sin6_addr.s6_addr.copy()


def _sim_is_ipv6_loopback(bytes: Array[UInt8, 16]) -> Bool:
    for i in range(15):
        if bytes[i] != UInt8(0):
            return False
    return bytes[15] == UInt8(1)


def _sim_format_ipv6_short(bytes: Array[UInt8, 16]) -> String:
    if _sim_is_ipv6_loopback(bytes):
        return String("::1")
    var hex = "0123456789abcdef".as_bytes()
    var out = String(capacity_bytes=39)
    for grp in range(8):
        if grp > 0:
            out += ":"
        var hi = Int(bytes[grp * 2])
        var lo = Int(bytes[grp * 2 + 1])
        out += chr(Int(hex[(hi >> 4) & 0xF]))
        out += chr(Int(hex[hi & 0xF]))
        out += chr(Int(hex[(lo >> 4) & 0xF]))
        out += chr(Int(hex[lo & 0xF]))
    return out^


def _sim_doorbell_wake(ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    var count_ptr = ctx.unsafe_bitcast[Int]()
    count_ptr[] += 1


struct SimProactor(Deinitable, not Movable, Proactor):
    """Seeded deterministic simulation proactor for virtual net/disk/clock/signal DST.
    """

    comptime Fd = Int32

    var config: ProactorConfig
    var faults: SimFaultConfig
    var strict_badf: Bool
    var rng: Xoshiro256StarStar
    var virtual_now_ns: UInt64
    var wall_clock_base_ns: Int64
    var wall_clock_skew_ns: Int64
    var flight: SimFlightRecorder
    var _next_seq: UInt64
    var _next_ephemeral_port: UInt16
    var _pending: List[_SimEvent]
    var _fds: List[_SimFdEntry]
    var _vfiles: List[_SimVFile]
    var _partitions: List[Tuple[Int32, Int32]]
    var _blackholed_fds: List[Int32]
    var _pending_signals: List[Int32]
    var _signal_total_injected: Int
    var _doorbell_wakes: Int
    var _sq_pending: Int
    var _sq_flushes: Int
    var _udp_dropped_count: Int
    var _udp_duplicated_count: Int
    var _tail_spike_count: Int
    var _dns_records: List[SimDnsRecord]
    var _dns_fail_once_ips: List[String]
    var _dns_lookup_count: Int
    var _dns_nxdomain_count: Int
    var _dns_failover_count: Int

    # Buffer pool + IOU_PBUF_RING_INC refcount tracking (sized once in __init__)
    var _buf_count: Int
    var _buf_mask: Int
    var _buf_size: Int
    var _pool_mem: List[UInt8]
    var allocated_slabs: Int
    var freed_slabs: Int
    var active_leases: List[UInt16]
    var kernel_done: List[Bool]
    var _buf_in_pool: List[Bool]
    var _next_bid: Int

    def __init__(
        out self,
        seed: UInt64 = 0x9E3779B97F4A7C15,
        config: ProactorConfig = ProactorConfig(),
        strict_badf: Bool = True,
    ):
        var actual_seed = (
            seed if seed != UInt64(0x9E3779B97F4A7C15) else config.seed
        )
        self.config = config.copy()
        self.config.seed = actual_seed
        self.faults = config.sim_faults.copy()
        self.strict_badf = strict_badf
        self.rng = Xoshiro256StarStar(actual_seed)
        self.virtual_now_ns = 0
        self.wall_clock_base_ns = SIM_DEFAULT_WALL_EPOCH_NS
        self.wall_clock_skew_ns = 0
        self.flight = SimFlightRecorder()
        self._next_seq = 1
        self._next_ephemeral_port = 40000
        self._pending = List[_SimEvent]()
        self._fds = List[_SimFdEntry]()
        self._vfiles = List[_SimVFile]()
        self._partitions = List[Tuple[Int32, Int32]]()
        self._blackholed_fds = List[Int32]()
        self._pending_signals = List[Int32]()
        self._signal_total_injected = 0
        self._doorbell_wakes = 0
        self._sq_pending = 0
        self._sq_flushes = 0
        self._udp_dropped_count = 0
        self._udp_duplicated_count = 0
        self._tail_spike_count = 0
        self._dns_records = List[SimDnsRecord]()
        self._dns_fail_once_ips = List[String]()
        self._dns_lookup_count = 0
        self._dns_nxdomain_count = 0
        self._dns_failover_count = 0

        var buf_count = self.config.validated_sim_pbuf_entries()
        var buf_size = self.config.validated_pbuf_size()
        self._buf_count = buf_count
        self._buf_mask = buf_count - 1
        self._buf_size = buf_size
        self._pool_mem = List[UInt8](unsafe_uninit_length=buf_count * buf_size)
        self.allocated_slabs = 0
        self.freed_slabs = 0
        self.active_leases = List[UInt16](length=buf_count, fill=UInt16(0))
        self.kernel_done = List[Bool](length=buf_count, fill=True)
        self._buf_in_pool = List[Bool](length=buf_count, fill=True)
        self._next_bid = 0

    def __init__(
        out self,
        seed: UInt64,
        faults: SimFaultConfig,
        config: ProactorConfig = ProactorConfig(),
        strict_badf: Bool = True,
    ):
        self.config = config.copy()
        self.config.seed = seed
        self.config.sim_faults = faults.copy()
        self.faults = faults.copy()
        self.strict_badf = strict_badf
        self.rng = Xoshiro256StarStar(seed)
        self.virtual_now_ns = 0
        self.wall_clock_base_ns = SIM_DEFAULT_WALL_EPOCH_NS
        self.wall_clock_skew_ns = 0
        self.flight = SimFlightRecorder()
        self._next_seq = 1
        self._next_ephemeral_port = 40000
        self._pending = List[_SimEvent]()
        self._fds = List[_SimFdEntry]()
        self._vfiles = List[_SimVFile]()
        self._partitions = List[Tuple[Int32, Int32]]()
        self._blackholed_fds = List[Int32]()
        self._pending_signals = List[Int32]()
        self._signal_total_injected = 0
        self._doorbell_wakes = 0
        self._sq_pending = 0
        self._sq_flushes = 0
        self._udp_dropped_count = 0
        self._udp_duplicated_count = 0
        self._tail_spike_count = 0
        self._dns_records = List[SimDnsRecord]()
        self._dns_fail_once_ips = List[String]()
        self._dns_lookup_count = 0
        self._dns_nxdomain_count = 0
        self._dns_failover_count = 0

        var buf_count = self.config.validated_sim_pbuf_entries()
        var buf_size = self.config.validated_pbuf_size()
        self._buf_count = buf_count
        self._buf_mask = buf_count - 1
        self._buf_size = buf_size
        self._pool_mem = List[UInt8](unsafe_uninit_length=buf_count * buf_size)
        self.allocated_slabs = 0
        self.freed_slabs = 0
        self.active_leases = List[UInt16](length=buf_count, fill=UInt16(0))
        self.kernel_done = List[Bool](length=buf_count, fill=True)
        self._buf_in_pool = List[Bool](length=buf_count, fill=True)
        self._next_bid = 0

    def __init__(
        out self,
        *,
        faults: SimFaultConfig,
        config: ProactorConfig = ProactorConfig(),
        strict_badf: Bool = True,
    ):
        self.config = config.copy()
        self.config.sim_faults = faults.copy()
        self.faults = faults.copy()
        self.strict_badf = strict_badf
        self.rng = Xoshiro256StarStar(config.seed)
        self.virtual_now_ns = 0
        self.wall_clock_base_ns = SIM_DEFAULT_WALL_EPOCH_NS
        self.wall_clock_skew_ns = 0
        self.flight = SimFlightRecorder()
        self._next_seq = 1
        self._next_ephemeral_port = 40000
        self._pending = List[_SimEvent]()
        self._fds = List[_SimFdEntry]()
        self._vfiles = List[_SimVFile]()
        self._partitions = List[Tuple[Int32, Int32]]()
        self._blackholed_fds = List[Int32]()
        self._pending_signals = List[Int32]()
        self._signal_total_injected = 0
        self._doorbell_wakes = 0
        self._sq_pending = 0
        self._sq_flushes = 0
        self._udp_dropped_count = 0
        self._udp_duplicated_count = 0
        self._tail_spike_count = 0
        self._dns_records = List[SimDnsRecord]()
        self._dns_fail_once_ips = List[String]()
        self._dns_lookup_count = 0
        self._dns_nxdomain_count = 0
        self._dns_failover_count = 0

        var buf_count = self.config.validated_sim_pbuf_entries()
        var buf_size = self.config.validated_pbuf_size()
        self._buf_count = buf_count
        self._buf_mask = buf_count - 1
        self._buf_size = buf_size
        self._pool_mem = List[UInt8](unsafe_uninit_length=buf_count * buf_size)
        self.allocated_slabs = 0
        self.freed_slabs = 0
        self.active_leases = List[UInt16](length=buf_count, fill=UInt16(0))
        self.kernel_done = List[Bool](length=buf_count, fill=True)
        self._buf_in_pool = List[Bool](length=buf_count, fill=True)
        self._next_bid = 0

    # ===-------------------------------------------------------------------===#
    # Virtual Monotonic Clock, WallClock & Virtual Signals (`6.3`)
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def now_ns_ptr(self) -> ImmPointer[UInt64, MutUnsafeUntrackedOrigin]:
        return Pointer(to=self.virtual_now_ns).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

    @inline(.always)
    def advance_clock(mut self, delta_ns: UInt64):
        self.virtual_now_ns += delta_ns

    @inline(.always)
    def wall_now_ns(self) -> Int64:
        """Returns virtual wall-clock time (epoch + monotonic + NTP skew/jumps).
        """
        return (
            self.wall_clock_base_ns
            + Int64(self.virtual_now_ns)
            + self.wall_clock_skew_ns
        )

    @inline(.always)
    def proactor_wall_now_ns(self) -> UInt64:
        var w = self.wall_now_ns()
        return UInt64(w) if w > 0 else UInt64(0)

    def fill_random(mut self, buf: Span[mut=True, UInt8, _]) raises IoError:
        """Deterministically fills `buf` from `SimProactor`'s seeded `Xoshiro256StarStar` PRNG.
        """
        var n = len(buf)
        var i = 0
        while i + 8 <= n:
            var r = self.rng.next_u64()
            for b in range(8):
                buf[i + b] = UInt8((r >> UInt64(b * 8)) & UInt64(0xFF))
            i += 8
        if i < n:
            var r = self.rng.next_u64()
            var b = 0
            while i < n:
                buf[i] = UInt8((r >> UInt64(b * 8)) & UInt64(0xFF))
                i += 1
                b += 1

    def create_virtual_symlink(
        mut self, path: String, target: String
    ) raises IoError:
        """Creates a deterministic virtual symlink in `SimProactor`'s VFS for DST testing.
        """
        var norm = _sim_normalize_path(path)
        if norm == "" or norm == "/" or self._find_vfile(norm) >= 0:
            raise IoError.EXIST
        self._vfiles.append(
            _SimVFile(
                norm,
                is_dir=False,
                mode=S_IFLNK | UInt32(0o777),
                mtime_ns=Int64(self.virtual_now_ns),
                symlink_target=target,
            )
        )

    def canonicalize_sim_path(self, path: String) raises IoError -> String:
        """Deterministically resolves `.`, `..`, and virtual symlinks in `SimProactor`'s VFS.
        """
        if path.byte_length() == 0:
            raise IoError.NOENT
        var cur = _sim_resolve_segments(path)
        var hops = 0
        while hops < 40:
            var norm = _sim_normalize_path(cur)
            if norm == "/":
                return String("/")
            # Check prefix components for symlinks.
            var b = norm.as_bytes()
            var pos = 1 if (len(b) > 0 and b[0] == UInt8(ord("/"))) else 0
            var expanded = False
            while pos < len(b):
                var next_slash = pos
                while next_slash < len(b) and b[next_slash] != UInt8(ord("/")):
                    next_slash += 1
                var prefix = String(capacity_bytes=next_slash)
                for k in range(next_slash):
                    prefix += chr(Int(b[k]))
                var pidx = self._find_vfile(prefix)
                if pidx >= 0 and (
                    (self._vfiles[pidx].mode & S_IFMT) == S_IFLNK
                ):
                    var tgt = self._vfiles[pidx].symlink_target
                    # Parent of prefix
                    var parent = String("/")
                    var last_slash = -1
                    var pb = prefix.as_bytes()
                    for k in range(len(pb)):
                        if pb[k] == UInt8(ord("/")):
                            last_slash = k
                    if last_slash > 0:
                        parent = String(capacity_bytes=last_slash)
                        for k in range(last_slash):
                            parent += chr(Int(pb[k]))
                    var resolved_prefix = _sim_join_paths(parent, tgt)
                    if next_slash < len(b):
                        var rest = String(capacity_bytes=len(b) - next_slash)
                        for k in range(next_slash, len(b)):
                            rest += chr(Int(b[k]))
                        cur = _sim_resolve_segments(resolved_prefix + rest)
                    else:
                        cur = _sim_resolve_segments(resolved_prefix)
                    hops += 1
                    expanded = True
                    break
                pos = next_slash + 1
            if not expanded:
                var vidx = self._find_vfile(norm)
                if vidx < 0:
                    raise IoError.NOENT
                return norm^
        raise IoError.LOOP

    @inline(.always)
    def set_wall_clock_skew_ns(mut self, skew_ns: Int64):
        """Sets absolute wall-clock skew relative to monotonic time (may be negative).
        """
        self.wall_clock_skew_ns = skew_ns
        self.flight.record(
            self.virtual_now_ns,
            FLIGHT_WALL_JUMP,
            -1,
            Int32(skew_ns & 0x7FFF_FFFF),
        )

    @inline(.always)
    def advance_wall_clock_jump(mut self, delta_ns: Int64):
        """Injects a forward or backward NTP wall-clock step without moving monotonic time.
        """
        self.wall_clock_skew_ns += delta_ns
        self.flight.record(
            self.virtual_now_ns,
            FLIGHT_WALL_JUMP,
            -1,
            Int32(delta_ns) if delta_ns >= -2_000_000_000
            and delta_ns
            <= 2_000_000_000 else (
                Int32(2_000_000_000) if delta_ns > 0 else Int32(-2_000_000_000)
            ),
        )

    def inject_signal(mut self, sig: Int32):
        """Enqueues a virtual POSIX signal (e.g. `SIGINT=2`, `SIGTERM=15`, `SIGHUP=1`).
        """
        self._pending_signals.append(sig)
        self._signal_total_injected += 1
        self.flight.record(self.virtual_now_ns, FLIGHT_SIGNAL, -1, sig)

    def pop_signal(mut self) -> Optional[Int32]:
        """Pops the oldest pending virtual signal in FIFO order."""
        if len(self._pending_signals) == 0:
            return None
        var sig = self._pending_signals[0]
        for i in range(1, len(self._pending_signals)):
            self._pending_signals[i - 1] = self._pending_signals[i]
        _ = self._pending_signals.pop()
        return Optional(sig)

    @inline(.always)
    def pending_signal_count(self) -> Int:
        return len(self._pending_signals)

    def has_pending_signal(self, sig: Int32) -> Bool:
        for i in range(len(self._pending_signals)):
            if self._pending_signals[i] == sig:
                return True
        return False

    # ===-------------------------------------------------------------------===#
    # Virtual DNS Mock Records & Fault Injection (`6.3`)
    # ===-------------------------------------------------------------------===#

    def add_dns_record(
        mut self,
        host: String,
        addrs: List[String],
        ttl_ns: UInt64 = UInt64(0),
    ):
        """Registers or replaces a virtual DNS record for `host` (`ttl_ns == 0` never expires).
        """
        var exp = (self.virtual_now_ns + ttl_ns) if ttl_ns > 0 else UInt64(0)
        for i in range(len(self._dns_records)):
            if self._dns_records[i].host == host:
                self._dns_records[i].addrs = addrs.copy()
                self._dns_records[i].port = 0
                self._dns_records[i].ttl_ns = ttl_ns
                self._dns_records[i].inserted_at_ns = self.virtual_now_ns
                self._dns_records[i].expires_at_ns = exp
                self._dns_records[i].lookup_count = 0
                return
        self._dns_records.append(
            SimDnsRecord(
                host=host,
                addrs=addrs.copy(),
                port=0,
                ttl_ns=ttl_ns,
                inserted_at_ns=self.virtual_now_ns,
                expires_at_ns=exp,
                lookup_count=0,
            )
        )

    def add_dns_record(
        mut self,
        host: String,
        ip: String,
        port: UInt16 = 0,
        ttl_ns: UInt64 = UInt64(0),
    ):
        """Adds a virtual DNS IP record (appends to existing non-expired entry for multi-record failover).
        """
        var exp = (self.virtual_now_ns + ttl_ns) if ttl_ns > 0 else UInt64(0)
        for i in range(len(self._dns_records)):
            if self._dns_records[i].host == host:
                var expired = (
                    self._dns_records[i].ttl_ns > 0
                    and self.virtual_now_ns
                    >= self._dns_records[i].expires_at_ns
                )
                if expired:
                    var fresh = List[String](capacity=1)
                    fresh.append(ip)
                    self._dns_records[i].addrs = fresh^
                    self._dns_records[i].port = port
                    self._dns_records[i].ttl_ns = ttl_ns
                    self._dns_records[i].inserted_at_ns = self.virtual_now_ns
                    self._dns_records[i].expires_at_ns = exp
                    self._dns_records[i].lookup_count = 0
                    return
                var dup = False
                for j in range(len(self._dns_records[i].addrs)):
                    if self._dns_records[i].addrs[j] == ip:
                        dup = True
                        break
                if not dup:
                    self._dns_records[i].addrs.append(ip)
                if port != 0:
                    self._dns_records[i].port = port
                if ttl_ns > 0:
                    self._dns_records[i].ttl_ns = ttl_ns
                    self._dns_records[i].inserted_at_ns = self.virtual_now_ns
                    self._dns_records[i].expires_at_ns = exp
                return
        var addrs = List[String](capacity=1)
        addrs.append(ip)
        self._dns_records.append(
            SimDnsRecord(
                host=host,
                addrs=addrs^,
                port=port,
                ttl_ns=ttl_ns,
                inserted_at_ns=self.virtual_now_ns,
                expires_at_ns=exp,
                lookup_count=0,
            )
        )

    def remove_dns_record(mut self, host: String) -> Bool:
        """Removes any virtual DNS record registered for `host`."""
        for i in range(len(self._dns_records)):
            if self._dns_records[i].host == host:
                var last = len(self._dns_records) - 1
                if i != last:
                    self._dns_records[i] = self._dns_records[last].copy()
                _ = self._dns_records.pop()
                return True
        return False

    def clear_dns_records(mut self):
        """Clears all virtual DNS records and armed failover-once markers."""
        self._dns_records.clear()
        self._dns_fail_once_ips.clear()

    @inline(.always)
    def dns_lookup_count(self) -> Int:
        return self._dns_lookup_count

    @inline(.always)
    def dns_nxdomain_count(self) -> Int:
        return self._dns_nxdomain_count

    @inline(.always)
    def dns_failover_count(self) -> Int:
        return self._dns_failover_count

    def _arm_failover_ip_once(mut self, ip: String):
        for i in range(len(self._dns_fail_once_ips)):
            if self._dns_fail_once_ips[i] == ip:
                return
        self._dns_fail_once_ips.append(ip)

    def _consume_failover_ip_once(mut self, ip: String) -> Bool:
        var parsed_in = _sim_parse_ipv4_host(ip)
        for i in range(len(self._dns_fail_once_ips)):
            var matched = self._dns_fail_once_ips[i] == ip
            if not matched:
                if case .some(ip_u32) = parsed_in:
                    if case .some(rec_u32) = _sim_parse_ipv4_host(
                        self._dns_fail_once_ips[i]
                    ):
                        if ip_u32 == rec_u32:
                            matched = True
            if matched:
                var last = len(self._dns_fail_once_ips) - 1
                if i != last:
                    self._dns_fail_once_ips[i] = self._dns_fail_once_ips[last]
                _ = self._dns_fail_once_ips.pop()
                return True
        return False

    def lookup_dns_with_port(
        mut self, host: String
    ) raises IoError -> Tuple[List[String], UInt16]:
        """Resolves `host` against `SimProactor`'s virtual DNS table with fault injection (`6.3`).

        Respects `virtual_now_ns` TTL expiry, `SimFaultConfig.dns_delay_ns`,
        `dns_nxdomain_pct`, and `dns_failover_first_fail`, while keeping
        `"localhost"` -> `["127.0.0.1", "::1"]` working by default.
        """
        self._dns_lookup_count += 1
        var query_now_ns = self.virtual_now_ns
        if self.faults.has_fault(
            FAULT_DNS
        ) and self.faults.dns_delay_ns > UInt64(0):
            self.virtual_now_ns += self.faults.dns_delay_ns
        if (
            self.faults.has_fault(FAULT_DNS)
            and self.faults.dns_nxdomain_pct > UInt8(0)
            and self.rng.chance_pct(self.faults.dns_nxdomain_pct)
        ):
            self._dns_nxdomain_count += 1
            self.flight.record(
                self.virtual_now_ns, FLIGHT_FAULT, -1, IoError.NOENT.code
            )
            raise IoError.NOENT

        for i in range(len(self._dns_records)):
            if self._dns_records[i].host == host:
                if (
                    self._dns_records[i].ttl_ns > UInt64(0)
                    and query_now_ns >= self._dns_records[i].expires_at_ns
                ):
                    var last = len(self._dns_records) - 1
                    if i != last:
                        self._dns_records[i] = self._dns_records[last].copy()
                    _ = self._dns_records.pop()
                    raise IoError.NOENT
                self._dns_records[i].lookup_count += 1
                if len(self._dns_records[i].addrs) == 0:
                    raise IoError.NOENT
                var out = self._dns_records[i].addrs.copy()
                var port = self._dns_records[i].port
                if (
                    self.faults.has_fault(FAULT_DNS)
                    and self.faults.dns_failover_first_fail
                    and len(out) >= 2
                ):
                    self._arm_failover_ip_once(out[0])
                return (out^, port)

        if host == "localhost":
            var out = List[String](capacity=2)
            out.append(String("127.0.0.1"))
            out.append(String("::1"))
            return (out^, UInt16(0))
        raise IoError.NOENT

    def lookup_dns(mut self, host: String) raises IoError -> List[String]:
        """Resolves `host` against `SimProactor`'s virtual DNS table (`6.3`)."""
        var res = self.lookup_dns_with_port(host)
        return res[0].copy()

    # ===-------------------------------------------------------------------===#
    # Network Chaos: Partitions, Blackholes & Backpressure (`12.2`)
    # ===-------------------------------------------------------------------===#

    def partition_fd(mut self, a: Int32, b: Int32, bidirectional: Bool = True):
        """Drops packets/bytes sent from `a` -> `b` (and `b` -> `a` if `bidirectional`).
        """
        if not self.is_partitioned(a, b):
            self._partitions.append((a, b))
        if bidirectional and not self.is_partitioned(b, a):
            self._partitions.append((b, a))
        self.flight.record(self.virtual_now_ns, FLIGHT_PARTITION, a, b, 1)

    def heal_partition(
        mut self, a: Int32, b: Int32, bidirectional: Bool = True
    ):
        """Removes directional network partition between `a` and `b`."""
        var i = len(self._partitions) - 1
        while i >= 0:
            var p = self._partitions[i]
            if (p[0] == a and p[1] == b) or (
                bidirectional and p[0] == b and p[1] == a
            ):
                var last = len(self._partitions) - 1
                if i != last:
                    self._partitions[i] = self._partitions[last]
                _ = self._partitions.pop()
            i -= 1
        self.flight.record(self.virtual_now_ns, FLIGHT_PARTITION, a, b, 0)

    def heal_all_partitions(mut self):
        self._partitions.clear()
        self._blackholed_fds.clear()

    def is_partitioned(self, src_fd: Int32, dst_fd: Int32) -> Bool:
        for i in range(len(self._partitions)):
            if (
                self._partitions[i][0] == src_fd
                and self._partitions[i][1] == dst_fd
            ):
                return True
        return False

    def blackhole_fd(mut self, fd: Int32):
        """Silently drops all outbound traffic from `fd` without closing it."""
        if not self.is_blackholed(fd):
            self._blackholed_fds.append(fd)
        self.flight.record(self.virtual_now_ns, FLIGHT_PARTITION, fd, -1, 2)

    def unblackhole_fd(mut self, fd: Int32):
        var i = len(self._blackholed_fds) - 1
        while i >= 0:
            if self._blackholed_fds[i] == fd:
                var last = len(self._blackholed_fds) - 1
                if i != last:
                    self._blackholed_fds[i] = self._blackholed_fds[last]
                _ = self._blackholed_fds.pop()
            i -= 1

    def is_blackholed(self, fd: Int32) -> Bool:
        for i in range(len(self._blackholed_fds)):
            if self._blackholed_fds[i] == fd:
                return True
        return False

    def set_rx_buf_cap(mut self, fd: Int32, cap: Int):
        """Configures a bounded receive buffer cap (in bytes) on `fd` for backpressure tests.
        """
        var idx = Int(fd)
        if idx >= 0 and idx < len(self._fds):
            self._fds[idx].rx_buf_cap = cap if cap > 0 else 0

    @inline(.always)
    def _effective_rx_cap(self, idx: Int) -> Int:
        var per_fd = self._fds[idx].rx_buf_cap
        if per_fd > 0:
            return per_fd
        return self.faults.rx_buf_cap

    # ===-------------------------------------------------------------------===#
    # Crash-Consistent Storage Power-Loss Simulation (`12.2`)
    # ===-------------------------------------------------------------------===#

    @staticmethod
    def _tear_buffer(
        mut rng: Xoshiro256StarStar,
        durable: List[UInt8],
        dirty: List[UInt8],
        write_off: Int,
        write_len: Int,
        tear_sectors: Bool,
    ) -> List[UInt8]:
        """Simulates power loss on un-fsynced `dirty` writes vs `durable` disk state.
        """
        if not tear_sectors or write_len <= 1:
            return durable.copy()
        # 50% full rollback to durable; 50% torn prefix write (partial sectors landed).
        if rng.next_bound(2) == 0:
            return durable.copy()
        var out = durable.copy()
        var partial = Int(rng.next_bound(UInt64(write_len)))
        if partial == 0:
            return out^
        var end = write_off + partial
        if end > len(dirty):
            end = len(dirty)
        if end > len(out):
            out.resize(end, UInt8(0))
        for i in range(write_off, end):
            out[i] = dirty[i]
        return out^

    def simulate_power_loss(mut self, tear_sectors: Bool = True) -> Int:
        """Drops or tears all un-fsynced dirty file writes across the virtual filesystem.

        Returns the number of virtual files/FDs whose dirty state was lost or torn.
        """
        var affected = 0
        for i in range(len(self._vfiles)):
            if not self._vfiles[i].deleted and self._vfiles[i].has_dirty:
                var recovered = Self._tear_buffer(
                    self.rng,
                    self._vfiles[i].durable_data,
                    self._vfiles[i].dirty_data,
                    self._vfiles[i].last_write_off,
                    self._vfiles[i].last_write_len,
                    tear_sectors,
                )
                self._vfiles[i].dirty_data = recovered.copy()
                self._vfiles[i].durable_data = recovered^
                self._vfiles[i].has_dirty = False
                self._vfiles[i].last_write_len = 0
                affected += 1

        for i in range(len(self._fds)):
            if (
                self._fds[i].kind == _SIM_FD_FILE
                and self._fds[i].vfile_idx < 0
                and self._fds[i].disk_has_dirty
            ):
                var recovered = Self._tear_buffer(
                    self.rng,
                    self._fds[i].durable_disk_buf,
                    self._fds[i].disk_buf,
                    self._fds[i].disk_last_write_off,
                    self._fds[i].disk_last_write_len,
                    tear_sectors,
                )
                self._fds[i].disk_buf = recovered.copy()
                self._fds[i].durable_disk_buf = recovered^
                self._fds[i].disk_has_dirty = False
                self._fds[i].disk_last_write_len = 0
                affected += 1

        self.flight.record(
            self.virtual_now_ns,
            FLIGHT_POWER_LOSS,
            -1,
            Int32(affected),
            UInt32(1 if tear_sectors else 0),
        )
        return affected

    def crash_and_recover(mut self, tear_sectors: Bool = False) -> Int:
        """Simulates a full node power cut + reboot: drops dirty writes and closes all FDs.

        Durable `_vfiles` persist across reboot so reopened files see the post-crash image.
        """
        var affected = self.simulate_power_loss(tear_sectors)
        for i in range(len(self._fds)):
            if self._fds[i].kind != _SIM_FD_CLOSED and not self._fds[i].closed:
                self.close_fd(Int32(i))
        return affected

    def durable_file_size(self, fd: Int32) -> Int:
        """Returns the fsynced durable size of virtual file `fd`."""
        var idx = Int(fd)
        if (
            idx >= 0
            and idx < len(self._fds)
            and self._fds[idx].kind == _SIM_FD_FILE
        ):
            var vidx = self._fds[idx].vfile_idx
            if vidx >= 0 and vidx < len(self._vfiles):
                return len(self._vfiles[vidx].durable_data)
            return len(self._fds[idx].durable_disk_buf)
        return 0

    def is_file_dirty(self, fd: Int32) -> Bool:
        """Returns `True` if `fd` has un-fsynced writes in the page cache."""
        var idx = Int(fd)
        if (
            idx >= 0
            and idx < len(self._fds)
            and self._fds[idx].kind == _SIM_FD_FILE
        ):
            var vidx = self._fds[idx].vfile_idx
            if vidx >= 0 and vidx < len(self._vfiles):
                return self._vfiles[vidx].has_dirty
            return self._fds[idx].disk_has_dirty
        return False

    # ===-------------------------------------------------------------------===#
    # Invariants, Telemetry & Reproducer Diagnostics
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def pending_count(self) -> Int:
        var total = len(self._pending)
        for i in range(len(self._fds)):
            total += (
                len(self._fds[i].recv_waiters)
                + len(self._fds[i].recv_buf_waiters)
                + len(self._fds[i].recv_from_waiters)
                + len(self._fds[i].send_waiters)
                + len(self._fds[i].accept_waiters)
            )
        return total

    @inline(.always)
    def doorbell_wake_count(self) -> Int:
        return self._doorbell_wakes

    @inline(.always)
    def buf_count(self) -> Int:
        return self._buf_count

    @inline(.always)
    def buf_size(self) -> Int:
        return self._buf_size

    @inline(.always)
    def active_lease_total(self) -> Int:
        var total = 0
        var p = self.active_leases.unsafe_ptr()
        for i in range(self._buf_count):
            total += Int(p.unsafe_offset(i)[])
        return total

    @inline(.always)
    def verify_zero_leaks(self) -> Bool:
        return (
            self.allocated_slabs == self.freed_slabs
            and self.active_lease_total() == 0
        )

    @inline(.always)
    def open_fd_count(self) -> Int:
        """Returns the number of currently open virtual FDs."""
        var count = 0
        for i in range(len(self._fds)):
            if self._fds[i].kind != _SIM_FD_CLOSED and not self._fds[i].closed:
                count += 1
        return count

    def format_reproducer(self, max_entries: Int = 16) -> String:
        return self.flight.format_reproducer(
            self.config.seed, self.faults.fault_mask, max_entries
        )

    def verify_invariants(self, strict_fds: Bool = True) -> Bool:
        """Verifies end-of-simulation DST invariants (zero buffer leaks, zero pending ops, zero open FDs).
        """
        if not self.verify_zero_leaks():
            return False
        if self.pending_count() != 0:
            return False
        if strict_fds and self.open_fd_count() != 0:
            return False
        return True

    def assert_invariants(self, strict_fds: Bool = True) raises:
        """Raises a diagnostic `Error` with copy-pasteable reproducer if any invariant fails.
        """
        if not self.verify_zero_leaks():
            raise Error(
                String(
                    t"SimProactor buffer leak (seed={self.config.seed}):"
                    t" allocated_slabs={self.allocated_slabs}"
                    t" freed_slabs={self.freed_slabs}"
                    t" active_leases={self.active_lease_total()}\n"
                )
                + self.format_reproducer()
            )
        var pend = self.pending_count()
        if pend != 0:
            raise Error(
                String(
                    t"SimProactor stranded pending ops"
                    t" (seed={self.config.seed}): pending_count={pend}\n"
                )
                + self.format_reproducer()
            )
        if strict_fds:
            var open_fds = self.open_fd_count()
            if open_fds != 0:
                raise Error(
                    String(
                        t"SimProactor leaked open virtual FDs"
                        t" (seed={self.config.seed}):"
                        t" open_fd_count={open_fds}\n"
                    )
                    + self.format_reproducer()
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
        mut self,
        park_state: MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin],
    ) -> DoorbellHandle:
        return DoorbellHandle(
            park_state,
            _sim_doorbell_wake,
            Pointer(to=self._doorbell_wakes)
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            .unsafe_bitcast[NoneType](),
        )

    # ===-------------------------------------------------------------------===#
    # Virtual Network, Unix Socket, Pipe & Disk Management (`6.3`)
    # ===-------------------------------------------------------------------===#

    def _alloc_ephemeral_port(mut self, kind: UInt8) -> UInt16:
        for _ in range(65535):
            var cand = self._next_ephemeral_port
            self._next_ephemeral_port += 1
            if self._next_ephemeral_port < UInt16(1024):
                self._next_ephemeral_port = UInt16(40000)
            var in_use = False
            for i in range(len(self._fds)):
                if (
                    self._fds[i].kind == kind
                    and not self._fds[i].closed
                    and self._fds[i].port == cand
                ):
                    in_use = True
                    break
            if not in_use:
                return cand
        return UInt16(0)

    def create_socket_pair(mut self) -> Tuple[Int32, Int32]:
        """Creates a pair of connected bidirectional virtual TCP stream sockets.
        """
        var fd_a = Int32(len(self._fds))
        var fd_b = fd_a + 1
        self._fds.append(_SimFdEntry(_SIM_FD_TCP, fd_b))
        self._fds.append(_SimFdEntry(_SIM_FD_TCP, fd_a))
        return (fd_a, fd_b)

    def virtual_unix_pair(mut self) -> Tuple[Int32, Int32]:
        """Creates a pair of connected bidirectional virtual `AF_UNIX` stream sockets.
        """
        var fd_a = Int32(len(self._fds))
        var fd_b = fd_a + 1
        self._fds.append(_SimFdEntry(_SIM_FD_UNIX_STREAM, fd_b))
        self._fds.append(_SimFdEntry(_SIM_FD_UNIX_STREAM, fd_a))
        return (fd_a, fd_b)

    def virtual_pipe_pair(mut self) -> Tuple[Int32, Int32]:
        """Creates a unidirectional virtual `(reader, writer)` pipe pair."""
        var rfd = Int32(len(self._fds))
        var wfd = rfd + 1
        var r_entry = _SimFdEntry(_SIM_FD_PIPE, wfd)
        r_entry.wr_closed = True
        var w_entry = _SimFdEntry(_SIM_FD_PIPE, rfd)
        w_entry.rd_closed = True
        self._fds.append(r_entry^)
        self._fds.append(w_entry^)
        return (rfd, wfd)

    def create_listener(mut self) -> Int32:
        var fd = Int32(len(self._fds))
        self._fds.append(_SimFdEntry(_SIM_FD_TCP_LISTENER, -1))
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
        mut self, port_req: UInt16 = 0, family: Int32 = Int32(AF_INET)
    ) raises IoError -> Int32:
        """Binds a virtual TCP listener (IPv4 or IPv6) in `SimProactor`'s deterministic port table.
        """
        if family != Int32(AF_INET) and family != Int32(AF_INET6):
            raise IoError.NOT_SUPPORTED
        var port = port_req
        if port == UInt16(0):
            port = self._alloc_ephemeral_port(_SIM_FD_TCP_LISTENER)
            if port == UInt16(0):
                raise IoError.ADDRINUSE
        else:
            for i in range(len(self._fds)):
                if (
                    self._fds[i].kind == _SIM_FD_TCP_LISTENER
                    and not self._fds[i].closed
                    and self._fds[i].port == port
                    and self._fds[i].family == family
                ):
                    raise IoError.ADDRINUSE
        var fd = Int32(len(self._fds))
        self._fds.append(
            _SimFdEntry(
                kind=_SIM_FD_TCP_LISTENER,
                peer_fd=-1,
                port=port,
                family=family,
            )
        )
        return fd

    def virtual_unix_bind(mut self, path: String) raises IoError -> Int32:
        """Binds a virtual `AF_UNIX` stream listener at `path`."""
        if path.byte_length() == 0:
            raise IoError.INVAL
        for i in range(len(self._fds)):
            if (
                self._fds[i].kind == _SIM_FD_UNIX_LISTENER
                and not self._fds[i].closed
                and self._fds[i].unix_path == path
            ):
                raise IoError.ADDRINUSE
        var fd = Int32(len(self._fds))
        self._fds.append(
            _SimFdEntry(
                kind=_SIM_FD_UNIX_LISTENER,
                peer_fd=-1,
                port=0,
                unix_path=path,
            )
        )
        return fd

    def virtual_unix_connect(mut self, path: String) raises IoError -> Int32:
        """Connects a virtual `AF_UNIX` client socket to the listener at `path`.
        """
        var lfd: Int32 = -1
        for i in range(len(self._fds)):
            if (
                self._fds[i].kind == _SIM_FD_UNIX_LISTENER
                and not self._fds[i].closed
                and self._fds[i].unix_path == path
            ):
                lfd = Int32(i)
                break
        if lfd < 0:
            raise IoError.NOENT
        var pair = self.virtual_unix_pair()
        var cli_fd = pair[0]
        var srv_fd = pair[1]
        self._fds[Int(cli_fd)].unix_path = path
        self._fds[Int(srv_fd)].unix_path = path
        self.enqueue_incoming_conn(lfd, srv_fd)
        return cli_fd

    def virtual_tcp_local_port(self, fd: Int32) raises IoError -> UInt16:
        """Returns the virtual bound/local port for a listener, stream, or UDP socket.
        """
        var idx = Int(fd)
        if (
            idx >= 0
            and idx < len(self._fds)
            and not self._fds[idx].closed
            and (
                self._fds[idx].kind == _SIM_FD_TCP_LISTENER
                or self._fds[idx].kind == _SIM_FD_TCP
                or self._fds[idx].kind == _SIM_FD_UDP
            )
        ):
            return self._fds[idx].port
        raise IoError.BADF

    def virtual_tcp_peer_port(self, fd: Int32) raises IoError -> UInt16:
        """Returns the peer port for a connected virtual TCP or UDP socket."""
        var idx = Int(fd)
        if idx >= 0 and idx < len(self._fds) and not self._fds[idx].closed:
            if self._fds[idx].kind == _SIM_FD_TCP:
                var peer = Int(self._fds[idx].peer_fd)
                if peer >= 0 and peer < len(self._fds):
                    return self._fds[peer].port
            elif self._fds[idx].kind == _SIM_FD_UDP:
                if self._fds[idx].connected_udp_port != 0:
                    return self._fds[idx].connected_udp_port
                raise IoError.NOTCONN
        raise IoError.BADF

    def virtual_fd_family(self, fd: Int32) raises IoError -> Int32:
        """Returns the stored address family (`AF_INET` / `AF_INET6`) for a virtual socket FD.
        """
        var idx = Int(fd)
        if (
            idx >= 0
            and idx < len(self._fds)
            and not self._fds[idx].closed
            and (
                self._fds[idx].kind == _SIM_FD_TCP_LISTENER
                or self._fds[idx].kind == _SIM_FD_TCP
                or self._fds[idx].kind == _SIM_FD_UDP
            )
        ):
            return self._fds[idx].family
        raise IoError.BADF

    def _make_virtual_sockaddr(
        self, family: Int32, port: UInt16
    ) -> Tuple[sockaddr_storage, UInt32]:
        var out_storage = sockaddr_storage()
        if family == Int32(AF_INET6):
            var lo6 = Array[UInt8, 16](fill=UInt8(0))
            lo6[15] = UInt8(1)
            var sa6 = make_sockaddr_in6(lo6, port)
            Pointer(to=out_storage).unsafe_bitcast[sockaddr_in6]().unsafe_write(
                sa6^
            )
            return (out_storage^, UInt32(size_of[sockaddr_in6]()))
        var sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), port)
        Pointer(to=out_storage).unsafe_bitcast[sockaddr_in]().unsafe_write(sa^)
        return (out_storage^, UInt32(size_of[sockaddr_in]()))

    def virtual_local_addr(
        self, fd: Int32
    ) raises IoError -> Tuple[sockaddr_storage, UInt32]:
        """Returns the virtual local `sockaddr_storage` (IPv4 `127.0.0.1` or IPv6 `::1`).
        """
        var port = self.virtual_tcp_local_port(fd)
        var fam = self.virtual_fd_family(fd)
        return self._make_virtual_sockaddr(fam, port)

    def virtual_peer_addr(
        self, fd: Int32
    ) raises IoError -> Tuple[sockaddr_storage, UInt32]:
        """Returns the virtual peer `sockaddr_storage` (IPv4 `127.0.0.1` or IPv6 `::1`).
        """
        var port = self.virtual_tcp_peer_port(fd)
        var fam = self.virtual_fd_family(fd)
        return self._make_virtual_sockaddr(fam, port)

    def virtual_tcp_connect(
        mut self, target_port: UInt16, family: Int32 = Int32(AF_UNSPEC)
    ) raises IoError -> Int32:
        """Connects a virtual client socket to a virtual listener bound on `target_port`.
        """
        var lfd: Int32 = -1
        for i in range(len(self._fds)):
            if (
                self._fds[i].kind == _SIM_FD_TCP_LISTENER
                and not self._fds[i].closed
                and self._fds[i].port == target_port
                and (
                    family == Int32(AF_UNSPEC) or self._fds[i].family == family
                )
            ):
                lfd = Int32(i)
                break
        if lfd < 0:
            raise IoError.CONNREFUSED
        var l_fam = self._fds[Int(lfd)].family
        var pair = self.create_socket_pair()
        var cli_fd = pair[0]
        var srv_fd = pair[1]
        var cli_port = self._alloc_ephemeral_port(_SIM_FD_TCP)
        self._fds[Int(cli_fd)].port = cli_port
        self._fds[Int(cli_fd)].family = l_fam
        self._fds[Int(srv_fd)].port = target_port
        self._fds[Int(srv_fd)].family = l_fam
        self.enqueue_incoming_conn(lfd, srv_fd)
        return cli_fd

    def virtual_tcp_connect_addr(
        mut self, addr_storage: sockaddr_storage
    ) raises IoError -> Int32:
        """Connects a virtual client socket from `sockaddr_storage` (supporting IPv4/IPv6 & DNS failover).
        """
        var fam = sockaddr_storage_family(addr_storage)
        var target_port: UInt16
        var target_ip: String
        if fam == AF_INET:
            comptime if CompilationTarget.is_macos():
                var sa_ptr = Pointer(to=addr_storage).unsafe_bitcast[
                    sockaddr_in_macos
                ]()
                target_port = ntohs(sa_ptr[].sin_port)
                target_ip = _sim_format_ipv4_host(
                    ntohl(sa_ptr[].sin_addr.s_addr)
                )
            else:
                var sa_ptr = Pointer(to=addr_storage).unsafe_bitcast[
                    sockaddr_in_linux
                ]()
                target_port = ntohs(sa_ptr[].sin_port)
                target_ip = _sim_format_ipv4_host(
                    ntohl(sa_ptr[].sin_addr.s_addr)
                )
        elif fam == AF_INET6:
            comptime if CompilationTarget.is_macos():
                var sa6_ptr = Pointer(to=addr_storage).unsafe_bitcast[
                    sockaddr_in6_macos
                ]()
                target_port = ntohs(sa6_ptr[].sin6_port)
            else:
                var sa6_ptr = Pointer(to=addr_storage).unsafe_bitcast[
                    sockaddr_in6_linux
                ]()
                target_port = ntohs(sa6_ptr[].sin6_port)
            target_ip = _sim_format_ipv6_short(
                _sim_sockaddr_ipv6_bytes(addr_storage)
            )
        else:
            raise IoError.NOT_SUPPORTED

        if target_ip.byte_length() > 0 and self._consume_failover_ip_once(
            target_ip
        ):
            self._dns_failover_count += 1
            self.flight.record(
                self.virtual_now_ns, FLIGHT_FAULT, -1, IoError.CONNREFUSED.code
            )
            raise IoError.CONNREFUSED
        return self.virtual_tcp_connect(target_port, Int32(fam))

    def virtual_shutdown(mut self, fd: Int32, how: Int32) raises IoError:
        """Performs virtual TCP/Unix half-close (`SHUT_RD=0`, `SHUT_WR=1`, `SHUT_RDWR=2`).
        """
        var idx = Int(fd)
        if (
            idx < 0
            or idx >= len(self._fds)
            or self._fds[idx].closed
            or not _is_stream_kind(self._fds[idx].kind)
        ):
            raise IoError.BADF
        if how == 0 or how == 2:
            self._fds[idx].rd_closed = True
            var peer_r = Int(self._fds[idx].peer_fd)
            if peer_r >= 0 and peer_r < len(self._fds):
                self._fds[peer_r].peer_rd_closed = True
            while len(self._fds[idx].recv_waiters) > 0:
                var w = self._fds[idx].recv_waiters[0].copy()
                for i in range(1, len(self._fds[idx].recv_waiters)):
                    self._fds[idx].recv_waiters[i - 1] = (
                        self._fds[idx].recv_waiters[i].copy()
                    )
                _ = self._fds[idx].recv_waiters.pop()
                self._schedule_event(w.op, UInt64(0), 0, 0)
            while len(self._fds[idx].recv_buf_waiters) > 0:
                var w = self._fds[idx].recv_buf_waiters[0].copy()
                for i in range(1, len(self._fds[idx].recv_buf_waiters)):
                    self._fds[idx].recv_buf_waiters[i - 1] = (
                        self._fds[idx].recv_buf_waiters[i].copy()
                    )
                _ = self._fds[idx].recv_buf_waiters.pop()
                self._schedule_event(w.op, UInt64(0), 0, 0)
            # Fail any parked senders waiting on our rx_buf with EPIPE.
            while len(self._fds[idx].send_waiters) > 0:
                var sw = self._fds[idx].send_waiters[0].copy()
                for i in range(1, len(self._fds[idx].send_waiters)):
                    self._fds[idx].send_waiters[i - 1] = (
                        self._fds[idx].send_waiters[i].copy()
                    )
                _ = self._fds[idx].send_waiters.pop()
                self._schedule_event(sw.op, UInt64(0), IoError.PIPE.code, 0)
        if how == 1 or how == 2:
            self._fds[idx].wr_closed = True
            var peer = Int(self._fds[idx].peer_fd)
            if peer >= 0 and peer < len(self._fds):
                var j = 0
                while j < len(self._fds[peer].send_waiters):
                    if self._fds[peer].send_waiters[j].src_fd == fd:
                        var sw = self._fds[peer].send_waiters[j].copy()
                        for k in range(
                            j + 1, len(self._fds[peer].send_waiters)
                        ):
                            self._fds[peer].send_waiters[k - 1] = (
                                self._fds[peer].send_waiters[k].copy()
                            )
                        _ = self._fds[peer].send_waiters.pop()
                        self._schedule_event(
                            sw.op, UInt64(0), IoError.PIPE.code, 0
                        )
                    else:
                        j += 1
                self._fds[peer].peer_closed = True
                self._drain_recv_waiters(peer)

    def virtual_udp_unbound(mut self, family: Int32 = Int32(AF_INET)) -> Int32:
        """Creates an unbound virtual UDP socket (zero OS FDs opened)."""
        var fd = Int32(len(self._fds))
        self._fds.append(
            _SimFdEntry(kind=_SIM_FD_UDP, peer_fd=-1, port=0, family=family)
        )
        return fd

    def virtual_udp_bind(
        mut self,
        port_req: UInt16 = 0,
        reuse_port: Bool = False,
        family: Int32 = Int32(AF_INET),
    ) raises IoError -> Int32:
        """Binds a virtual UDP socket (IPv4 or IPv6) in `SimProactor`'s deterministic port table.
        """
        if family != Int32(AF_INET) and family != Int32(AF_INET6):
            raise IoError.NOT_SUPPORTED
        var port = port_req
        if port == UInt16(0):
            port = self._alloc_ephemeral_port(_SIM_FD_UDP)
            if port == UInt16(0):
                raise IoError.ADDRINUSE
        elif not reuse_port:
            for i in range(len(self._fds)):
                if (
                    self._fds[i].kind == _SIM_FD_UDP
                    and not self._fds[i].closed
                    and self._fds[i].port == port
                    and self._fds[i].family == family
                ):
                    raise IoError.ADDRINUSE
        var fd = Int32(len(self._fds))
        self._fds.append(
            _SimFdEntry(kind=_SIM_FD_UDP, peer_fd=-1, port=port, family=family)
        )
        return fd

    def virtual_udp_local_port(self, fd: Int32) raises IoError -> UInt16:
        """Returns the bound virtual UDP port for `fd`."""
        var idx = Int(fd)
        if (
            idx >= 0
            and idx < len(self._fds)
            and not self._fds[idx].closed
            and self._fds[idx].kind == _SIM_FD_UDP
        ):
            return self._fds[idx].port
        raise IoError.BADF

    def virtual_udp_connect(
        mut self, fd: Int32, target_port: UInt16, target_ip: UInt32 = 0x7F000001
    ) raises IoError:
        """Associates a default destination `(target_ip, target_port)` on virtual UDP `fd`.
        """
        var idx = Int(fd)
        if (
            idx < 0
            or idx >= len(self._fds)
            or self._fds[idx].closed
            or self._fds[idx].kind != _SIM_FD_UDP
        ):
            raise IoError.BADF
        if self._fds[idx].port == 0:
            self._fds[idx].port = self._alloc_ephemeral_port(_SIM_FD_UDP)
        self._fds[idx].connected_udp_port = target_port
        self._fds[idx].connected_udp_ip = target_ip

    def _find_udp_fd_by_port(self, port: UInt16) -> Int:
        if port == 0:
            return -1
        for i in range(len(self._fds)):
            if (
                self._fds[i].kind == _SIM_FD_UDP
                and not self._fds[i].closed
                and self._fds[i].port == port
            ):
                return i
        return -1

    def push_udp_datagram(
        mut self,
        fd: Int32,
        data: Span[UInt8, _],
        src_port: UInt16 = 0,
        src_ip: UInt32 = UInt32(0x7F000001),
    ):
        """Injects a datagram directly into virtual UDP `fd` and wakes parked waiters.
        """
        var idx = Int(fd)
        if (
            idx < 0
            or idx >= len(self._fds)
            or self._fds[idx].kind != _SIM_FD_UDP
        ):
            return
        if self._fds[idx].closed:
            return
        var payload = List[UInt8](capacity=len(data))
        for i in range(len(data)):
            payload.append(data[i])
        self._fds[idx].dgram_queue.append(
            _SimDatagram(payload^, src_ip, src_port)
        )
        if (
            len(self._fds[idx].dgram_queue) >= 2
            and self.faults.has_fault(FAULT_REORDER)
            and self.rng.chance_pct(self.faults.reorder_pct)
        ):
            var last = len(self._fds[idx].dgram_queue) - 1
            var swap_i = Int(self.rng.next_bound(UInt64(last)))
            var tmp = self._fds[idx].dgram_queue[swap_i].copy()
            self._fds[idx].dgram_queue[swap_i] = (
                self._fds[idx].dgram_queue[last].copy()
            )
            self._fds[idx].dgram_queue[last] = tmp^
        self._drain_udp_waiters(idx)

    def _drain_udp_waiters(mut self, idx: Int):
        if (
            idx < 0
            or idx >= len(self._fds)
            or self._fds[idx].kind != _SIM_FD_UDP
        ):
            return
        while len(self._fds[idx].dgram_queue) > 0 and (
            len(self._fds[idx].recv_from_waiters) > 0
            or len(self._fds[idx].recv_waiters) > 0
        ):
            var dgram = self._fds[idx].dgram_queue[0].copy()
            for i in range(1, len(self._fds[idx].dgram_queue)):
                self._fds[idx].dgram_queue[i - 1] = (
                    self._fds[idx].dgram_queue[i].copy()
                )
            _ = self._fds[idx].dgram_queue.pop()

            if len(self._fds[idx].recv_from_waiters) > 0:
                var w = self._fds[idx].recv_from_waiters[0].copy()
                for i in range(1, len(self._fds[idx].recv_from_waiters)):
                    self._fds[idx].recv_from_waiters[i - 1] = (
                        self._fds[idx].recv_from_waiters[i].copy()
                    )
                _ = self._fds[idx].recv_from_waiters.pop()
                var buf_len = _sim_msghdr_iov_buf_len(w.msg)
                var copied = 0
                if case .some(dst_ptr) = buf_len[0]:
                    var cap = buf_len[1]
                    copied = len(dgram.data) if len(dgram.data) <= cap else cap
                    var byte_ptr = dst_ptr.unsafe_bitcast[UInt8]()
                    for i in range(copied):
                        byte_ptr[unsafe_offset=i] = dgram.data[i]
                _sim_msghdr_write_src(
                    w.msg,
                    self._fds[idx].family == Int32(AF_INET6),
                    dgram.src_ip,
                    dgram.src_port,
                )
                var delay = self._sample_delay()
                self._schedule_event(w.op, delay, Int32(copied), 0)
            elif len(self._fds[idx].recv_waiters) > 0:
                var w = self._fds[idx].recv_waiters[0].copy()
                for i in range(1, len(self._fds[idx].recv_waiters)):
                    self._fds[idx].recv_waiters[i - 1] = (
                        self._fds[idx].recv_waiters[i].copy()
                    )
                _ = self._fds[idx].recv_waiters.pop()
                var copied = (
                    len(dgram.data) if len(dgram.data) <= w.length else w.length
                )
                if case .some(buf_ptr) = w.buf:
                    for i in range(copied):
                        buf_ptr[unsafe_offset=i] = dgram.data[i]
                var delay = self._sample_delay()
                self._schedule_event(w.op, delay, Int32(copied), 0)

    def _find_vfile(self, path: String) -> Int:
        var norm = _sim_normalize_path(path)
        for i in range(len(self._vfiles)):
            if not self._vfiles[i].deleted and self._vfiles[i].path == norm:
                return i
        return -1

    def virtual_file_open(
        mut self, path: String, flags: c_int, mode: c_int = 0o644
    ) raises IoError -> Int32:
        """Opens or creates a crash-consistent virtual file in `SimProactor`'s virtual FS.
        """
        if (flags & (O_DIRECTORY | O_NOFOLLOW | O_EXCL)) != c_int(0):
            return self.virtual_file_open_at(Int32(AT_FDCWD), path, flags, mode)
        var norm = _sim_normalize_path(path)
        var vidx = self._find_vfile(norm)
        if vidx < 0:
            if (flags & O_CREAT) == c_int(0):
                raise IoError.NOENT
            vidx = len(self._vfiles)
            self._vfiles.append(
                _SimVFile(
                    norm,
                    is_dir=False,
                    mode=S_IFREG | (UInt32(mode) & UInt32(0o777)),
                    mtime_ns=Int64(self.virtual_now_ns),
                )
            )
        else:
            if self._vfiles[vidx].is_dir:
                raise _SIM_ERR_ISDIR
            if (flags & O_TRUNC) != c_int(0):
                self._vfiles[vidx].dirty_data.clear()
                self._vfiles[vidx].has_dirty = True
                self._vfiles[vidx].last_write_off = 0
                self._vfiles[vidx].last_write_len = 0
                self._vfiles[vidx].mtime_ns = Int64(self.virtual_now_ns)
        var fd = Int32(len(self._fds))
        self._fds.append(
            _SimFdEntry(kind=_SIM_FD_FILE, peer_fd=-1, port=0, vfile_idx=vidx)
        )
        return fd

    def virtual_read_dir(self, path: String) raises IoError -> List[String]:
        """Lists immediate child names of virtual directory `path`."""
        var norm = _sim_normalize_path(path)
        if norm != "/":
            var didx = self._find_vfile(norm)
            if didx < 0:
                raise IoError.NOENT
            if not self._vfiles[didx].is_dir:
                raise _SIM_ERR_NOTDIR
        var out = List[String]()
        for i in range(len(self._vfiles)):
            if self._vfiles[i].deleted:
                continue
            if case .some(name) = _sim_direct_child_name(
                self._vfiles[i].path, norm
            ):
                var dup = False
                for j in range(len(out)):
                    if out[j] == name:
                        dup = True
                        break
                if not dup:
                    out.append(name.copy())
        return out^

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
        while len(self._fds[idx].recv_from_waiters) > 0:
            var w = self._fds[idx].recv_from_waiters[0].copy()
            for i in range(1, len(self._fds[idx].recv_from_waiters)):
                self._fds[idx].recv_from_waiters[i - 1] = (
                    self._fds[idx].recv_from_waiters[i].copy()
                )
            _ = self._fds[idx].recv_from_waiters.pop()
            self._schedule_event(w.op, UInt64(0), IoError.CANCELED.code, 0)
        while len(self._fds[idx].send_waiters) > 0:
            var sw = self._fds[idx].send_waiters[0].copy()
            for i in range(1, len(self._fds[idx].send_waiters)):
                self._fds[idx].send_waiters[i - 1] = (
                    self._fds[idx].send_waiters[i].copy()
                )
            _ = self._fds[idx].send_waiters.pop()
            self._schedule_event(sw.op, UInt64(0), IoError.PIPE.code, 0)
        while len(self._fds[idx].accept_waiters) > 0:
            var aop = self._fds[idx].accept_waiters[0]
            for i in range(1, len(self._fds[idx].accept_waiters)):
                self._fds[idx].accept_waiters[i - 1] = self._fds[
                    idx
                ].accept_waiters[i]
            _ = self._fds[idx].accept_waiters.pop()
            self._schedule_event(aop, UInt64(0), IoError.CANCELED.code, 0)
        while len(self._fds[idx].poll_read_waiters) > 0:
            var pop = self._fds[idx].poll_read_waiters[0]
            for i in range(1, len(self._fds[idx].poll_read_waiters)):
                self._fds[idx].poll_read_waiters[i - 1] = self._fds[
                    idx
                ].poll_read_waiters[i]
            _ = self._fds[idx].poll_read_waiters.pop()
            self._schedule_event(pop, UInt64(0), IoError.CANCELED.code, 0)
        while len(self._fds[idx].poll_write_waiters) > 0:
            var pop = self._fds[idx].poll_write_waiters[0]
            for i in range(1, len(self._fds[idx].poll_write_waiters)):
                self._fds[idx].poll_write_waiters[i - 1] = self._fds[
                    idx
                ].poll_write_waiters[i]
            _ = self._fds[idx].poll_write_waiters.pop()
            self._schedule_event(pop, UInt64(0), IoError.CANCELED.code, 0)
        if (
            _is_stream_kind(self._fds[idx].kind)
            or self._fds[idx].kind == _SIM_FD_PIPE
        ):
            var peer = Int(self._fds[idx].peer_fd)
            if peer >= 0 and peer < len(self._fds):
                var j = 0
                while j < len(self._fds[peer].send_waiters):
                    if self._fds[peer].send_waiters[j].src_fd == fd:
                        var sw = self._fds[peer].send_waiters[j].copy()
                        for k in range(
                            j + 1, len(self._fds[peer].send_waiters)
                        ):
                            self._fds[peer].send_waiters[k - 1] = (
                                self._fds[peer].send_waiters[k].copy()
                            )
                        _ = self._fds[peer].send_waiters.pop()
                        self._schedule_event(
                            sw.op, UInt64(0), IoError.CANCELED.code, 0
                        )
                    else:
                        j += 1
                if self._fds[peer].peer_fd == fd:
                    while len(self._fds[peer].poll_write_waiters) > 0:
                        var pop = self._fds[peer].poll_write_waiters[0]
                        for k in range(
                            1, len(self._fds[peer].poll_write_waiters)
                        ):
                            self._fds[peer].poll_write_waiters[
                                k - 1
                            ] = self._fds[peer].poll_write_waiters[k]
                        _ = self._fds[peer].poll_write_waiters.pop()
                        self._schedule_event(
                            pop, UInt64(0), IoError.CANCELED.code, 0
                        )
                self._fds[peer].peer_closed = True
                self._fds[peer].peer_rd_closed = True
                self._drain_recv_waiters(peer)

    def create_file(mut self, initial_size: Int = 0) -> Int32:
        var fd = Int32(len(self._fds))
        var entry = _SimFdEntry(_SIM_FD_FILE, -1)
        if initial_size > 0:
            entry.disk_buf.resize(initial_size, UInt8(0))
            entry.durable_disk_buf.resize(initial_size, UInt8(0))
        self._fds.append(entry^)
        return fd

    def file_size(self, fd: Int32) -> Int:
        var idx = Int(fd)
        if (
            idx >= 0
            and idx < len(self._fds)
            and self._fds[idx].kind == _SIM_FD_FILE
        ):
            var vidx = self._fds[idx].vfile_idx
            if vidx >= 0 and vidx < len(self._vfiles):
                return len(self._vfiles[vidx].dirty_data)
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
    def buf_ptr(
        self, bid: UInt16
    ) -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
        var b = Int(bid) & self._buf_mask
        return (
            self._pool_mem.unsafe_ptr()
            .unsafe_offset(b * self._buf_size)
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    def _alloc_bid(mut self) -> Optional[UInt16]:
        var in_pool = self._buf_in_pool.unsafe_ptr()
        for step in range(self._buf_count):
            var bid = (self._next_bid + step) & self._buf_mask
            if in_pool.unsafe_offset(bid)[]:
                in_pool.unsafe_offset(bid)[] = False
                self._next_bid = (bid + 1) & self._buf_mask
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
        var b = Int(bid) & self._buf_mask
        self._buf_in_pool.unsafe_ptr().unsafe_offset(b)[] = False
        self.active_leases.unsafe_ptr().unsafe_offset(b)[] += 1
        self.allocated_slabs += 1
        self.kernel_done.unsafe_ptr().unsafe_offset(b)[] = not inc_more
        return BufLease(bgid, UInt16(b), self.buf_ptr(UInt16(b)), length, flags)

    def mark_kernel_done(mut self, bid: UInt16):
        """Marks `bid` finished by kernel (`IOU_PBUF_RING_INC` final slice)."""
        var b = Int(bid) & self._buf_mask
        self.kernel_done.unsafe_ptr().unsafe_offset(b)[] = True
        var in_pool = self._buf_in_pool.unsafe_ptr().unsafe_offset(b)
        if (
            self.active_leases.unsafe_ptr().unsafe_offset(b)[] == 0
            and not in_pool[]
        ):
            in_pool[] = True
            self.freed_slabs += 1

    def take_lease_from_cqe(
        mut self, bgid: UInt16, res: Int32, flags: UInt32
    ) -> Optional[BufLease]:
        """Materializes a `BufLease` from a `recv_buffered` CQE result & flags.
        """
        if res <= 0 or (flags & IORING_CQE_F_BUFFER) == 0:
            return None
        var bid = UInt16((flags >> IORING_CQE_BUFFER_SHIFT) & 0xFFFF)
        var clamped = Int(res) if Int(res) <= self._buf_size else self._buf_size
        return BufLease(bgid, bid, self.buf_ptr(bid), clamped, flags)

    def take_lease_or_raise(
        mut self, bgid: UInt16, res: Int32, flags: UInt32
    ) raises IoError -> BufLease:
        """Materializes a `BufLease` or raises `IoError` if CQE failed."""
        if res < 0:
            raise IoError(res)
        if res == 0 or (flags & IORING_CQE_F_BUFFER) == 0:
            raise IoError.EOF
        var bid = UInt16((flags >> IORING_CQE_BUFFER_SHIFT) & 0xFFFF)
        var clamped = Int(res) if Int(res) <= self._buf_size else self._buf_size
        return BufLease(bgid, bid, self.buf_ptr(bid), clamped, flags)

    @inline(.always)
    def retain_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32) -> Bool:
        """Increments `active_leases[bid]` if currently leased (`> 0`)."""
        var b = Int(bid) & self._buf_mask
        var ap = self.active_leases.unsafe_ptr().unsafe_offset(b)
        if (
            ap[] == 0
            or ap[] == UInt16.max
            or self._buf_in_pool.unsafe_ptr().unsafe_offset(b)[]
        ):
            return False
        ap[] += 1
        return True

    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        """Decrements `active_leases[bid]`; returns buffer only when `active == 0 and kernel_done`.
        """
        var b = Int(bid) & self._buf_mask
        var ap = self.active_leases.unsafe_ptr().unsafe_offset(b)
        if ap[] > 0:
            ap[] -= 1
        var in_pool = self._buf_in_pool.unsafe_ptr().unsafe_offset(b)
        if (
            ap[] == 0
            and self.kernel_done.unsafe_ptr().unsafe_offset(b)[]
            and not in_pool[]
        ):
            in_pool[] = True
            self.freed_slabs += 1

    # ===-------------------------------------------------------------------===#
    # Internal Event Scheduling & Backpressure Draining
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
        if (
            self.faults.has_fault(FAULT_REORDER)
            and self.faults.reorder_pct > 0
            and self.rng.chance_pct(self.faults.reorder_pct)
        ):
            base = UInt64(100) + self.rng.next_bound(
                self.faults.max_delay_ns * 2 + 1
            )
        if (
            self.faults.has_fault(FAULT_TAIL_SPIKE)
            and self.faults.tail_spike_pct > 0
            and self.faults.tail_spike_max_ns > 0
            and self.rng.chance_pct(self.faults.tail_spike_pct)
        ):
            var spike = UInt64(1) + self.rng.next_bound(
                self.faults.tail_spike_max_ns
            )
            self._tail_spike_count += 1
            base += spike
        return base

    def _schedule_event(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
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
        if self.faults.has_fault(FAULT_SHORT_IO) and self.rng.chance_pct(
            self.faults.short_io_pct
        ):
            return 1 + Int(self.rng.next_bound(UInt64(total - 1)))
        return total

    def _drain_send_waiters(mut self, dst_idx: Int):
        """Resumes senders parked on `dst_idx`'s bounded `rx_buf_cap` once space opens.
        """
        if dst_idx < 0 or dst_idx >= len(self._fds):
            return
        var cap = self._effective_rx_cap(dst_idx)
        var avail_space = (
            cap - len(self._fds[dst_idx].rx_buf) if cap > 0 else 1_000_000
        )
        if (
            avail_space > 0
            or self._fds[dst_idx].closed
            or self._fds[dst_idx].rd_closed
        ):
            while len(self._fds[dst_idx].poll_write_waiters) > 0:
                var pop = self._fds[dst_idx].poll_write_waiters[0]
                for i in range(1, len(self._fds[dst_idx].poll_write_waiters)):
                    self._fds[dst_idx].poll_write_waiters[i - 1] = self._fds[
                        dst_idx
                    ].poll_write_waiters[i]
                _ = self._fds[dst_idx].poll_write_waiters.pop()
                self._schedule_event(pop, UInt64(0), Int32(0), 0)
        while len(self._fds[dst_idx].send_waiters) > 0:
            var free_space = (
                cap - len(self._fds[dst_idx].rx_buf) if cap > 0 else 1_000_000
            )
            if free_space <= 0:
                break
            var sw = self._fds[dst_idx].send_waiters[0].copy()
            for i in range(1, len(self._fds[dst_idx].send_waiters)):
                self._fds[dst_idx].send_waiters[i - 1] = (
                    self._fds[dst_idx].send_waiters[i].copy()
                )
            _ = self._fds[dst_idx].send_waiters.pop()
            var src_idx = Int(sw.src_fd)
            if src_idx >= 0 and src_idx < len(self._fds):
                if self._fds[src_idx].closed:
                    self._schedule_event(
                        sw.op, UInt64(0), IoError.CANCELED.code, 0
                    )
                    continue
                if self._fds[src_idx].wr_closed:
                    self._schedule_event(sw.op, UInt64(0), IoError.PIPE.code, 0)
                    continue
            if self._fds[dst_idx].closed or self._fds[dst_idx].rd_closed:
                self._schedule_event(sw.op, UInt64(0), IoError.PIPE.code, 0)
                continue
            var total_len = sw.length
            if sw.is_iov:
                total_len = 0
                if case .some(iov_ptr) = sw.iov:
                    for v in range(sw.length):
                        total_len += Int(iov_ptr[unsafe_offset=v].iov_len)
            var want = self._apply_short_len(total_len)
            var sent = want if want <= free_space else free_space
            if not self.is_blackholed(sw.src_fd) and not self.is_partitioned(
                sw.src_fd, Int32(dst_idx)
            ):
                if sw.is_iov:
                    if case .some(iov_ptr) = sw.iov:
                        var rem_send = sent
                        for v in range(sw.length):
                            if rem_send <= 0:
                                break
                            var vbase = iov_ptr[unsafe_offset=v].iov_base
                            var vlen = Int(iov_ptr[unsafe_offset=v].iov_len)
                            var take = vlen if vlen <= rem_send else rem_send
                            if vbase:
                                var src_p = ImmPointer[
                                    UInt8, ImmUnsafeUntrackedOrigin
                                ](unsafe_from_address=Int(vbase.value()))
                                for i in range(take):
                                    self._fds[dst_idx].rx_buf.append(
                                        src_p[unsafe_offset=i]
                                    )
                            rem_send -= take
                elif case .some(buf_ptr) = sw.buf:
                    for i in range(sent):
                        self._fds[dst_idx].rx_buf.append(
                            buf_ptr[unsafe_offset=i]
                        )
                self._drain_recv_waiters(dst_idx)
            var delay = self._sample_delay()
            if sw.is_zc and (
                not self.faults.has_fault(FAULT_DELAYED_NOTIF)
                or self.faults.delayed_notif_pct == 0
                or self.rng.chance_pct(self.faults.delayed_notif_pct)
            ):
                self._schedule_event(
                    sw.op, delay, Int32(sent), IORING_CQE_F_MORE
                )
                var notif_delay = (
                    delay + UInt64(10_000) + self.rng.next_bound(50_000)
                )
                self._schedule_event(
                    sw.op, notif_delay, 0, IORING_CQE_F_NOTIF, is_notif=True
                )
            else:
                self._schedule_event(sw.op, delay, Int32(sent), 0)

    def _drain_recv_waiters(mut self, idx: Int):
        """Wakes parked `recv` and `recv_buffered` waiters when data or peer EOF arrives.
        """
        if idx < 0 or idx >= len(self._fds):
            return
        if (
            not _is_stream_kind(self._fds[idx].kind)
            and self._fds[idx].kind != _SIM_FD_PIPE
        ):
            return
        if (
            len(self._fds[idx].rx_buf) > 0
            or self._fds[idx].peer_closed
            or self._fds[idx].rd_closed
        ):
            while len(self._fds[idx].poll_read_waiters) > 0:
                var pop = self._fds[idx].poll_read_waiters[0]
                for i in range(1, len(self._fds[idx].poll_read_waiters)):
                    self._fds[idx].poll_read_waiters[i - 1] = self._fds[
                        idx
                    ].poll_read_waiters[i]
                _ = self._fds[idx].poll_read_waiters.pop()
                var delay = self._sample_delay()
                self._schedule_event(pop, delay, Int32(0), 0)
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
                    var cap_len = w.length
                    if w.is_iov:
                        cap_len = 0
                        if case .some(iov_ptr) = w.iov:
                            for v in range(w.length):
                                cap_len += Int(iov_ptr[unsafe_offset=v].iov_len)
                    var n = self._apply_short_len(
                        cap_len if cap_len <= avail else avail
                    )
                    if w.is_iov:
                        if case .some(iov_ptr) = w.iov:
                            var rx_off = 0
                            for v in range(w.length):
                                if rx_off >= n:
                                    break
                                var vbase = iov_ptr[unsafe_offset=v].iov_base
                                var vlen = Int(iov_ptr[unsafe_offset=v].iov_len)
                                var take = vlen if vlen <= (n - rx_off) else (
                                    n - rx_off
                                )
                                if vbase:
                                    var dst_p = MutPointer[
                                        UInt8, MutUnsafeUntrackedOrigin
                                    ](unsafe_from_address=Int(vbase.value()))
                                    for i in range(take):
                                        dst_p[unsafe_offset=i] = self._fds[
                                            idx
                                        ].rx_buf[rx_off + i]
                                rx_off += take
                    elif case .some(buf_ptr) = w.buf:
                        for i in range(n):
                            buf_ptr[unsafe_offset=i] = self._fds[idx].rx_buf[i]
                    var rem = avail - n
                    for i in range(rem):
                        self._fds[idx].rx_buf[i] = self._fds[idx].rx_buf[n + i]
                    for _ in range(n):
                        _ = self._fds[idx].rx_buf.pop()
                    var delay = self._sample_delay()
                    self._schedule_event(w.op, delay, Int32(n), 0)
                    progressed = True
                    self._drain_send_waiters(idx)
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
                    self._drain_send_waiters(idx)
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
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        bgid: UInt16,
    ):
        var bid_opt = self._alloc_bid()
        guard case .some(bid) = bid_opt else:
            var delay = self._sample_delay()
            self._schedule_event(op, delay, IoError.NO_BUFS.code, 0)
            return

        var dst = self.buf_ptr(bid)
        var avail = len(self._fds[idx].rx_buf)
        var max_sz = self._buf_size
        var actual = self._apply_short_len(avail if avail <= max_sz else max_sz)
        for i in range(actual):
            dst[unsafe_offset=i] = self._fds[idx].rx_buf[i]
        if actual > 0:
            var rem = avail - actual
            for i in range(rem):
                self._fds[idx].rx_buf[i] = self._fds[idx].rx_buf[actual + i]
            for _ in range(actual):
                _ = self._fds[idx].rx_buf.pop()

        if actual <= 0:
            var b = Int(bid) & self._buf_mask
            self._buf_in_pool.unsafe_ptr().unsafe_offset(b)[] = True
            self.kernel_done.unsafe_ptr().unsafe_offset(b)[] = True
            var delay = self._sample_delay()
            self._schedule_event(op, delay, Int32(actual), 0)
            return

        var inc_more = self.faults.has_fault(
            FAULT_BUF_INC
        ) and self.rng.chance_pct(self.faults.buf_inc_pct)
        self.kernel_done.unsafe_ptr().unsafe_offset(
            Int(bid) & self._buf_mask
        )[] = not inc_more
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
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        listen_fd: Int32,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.ACCEPT
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        self.flight.record(self.virtual_now_ns, FLIGHT_ACCEPT, listen_fd, 0)
        var idx = Int(listen_fd)
        if (
            idx >= 0
            and idx < len(self._fds)
            and _is_listener_kind(self._fds[idx].kind)
        ):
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
        if self.strict_badf:
            self._schedule_event(op, delay, IoError.BADF.code, 0)
        else:
            self._schedule_event(op, delay, Int32(100), 0)

    def submit_recv(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.RECV
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        self.flight.record(self.virtual_now_ns, FLIGHT_RECV, fd, Int32(length))

        if self.faults.has_fault(FAULT_ENOBUFS) and self.rng.chance_pct(
            self.faults.enobufs_pct
        ):
            var delay = self._sample_delay()
            self.flight.record(
                self.virtual_now_ns, FLIGHT_FAULT, fd, IoError.NO_BUFS.code
            )
            self._schedule_event(op, delay, IoError.NO_BUFS.code, 0)
            return

        var idx = Int(fd)
        if (
            idx >= 0
            and idx < len(self._fds)
            and self._fds[idx].kind == _SIM_FD_UDP
        ):
            if self._fds[idx].closed:
                var delay = self._sample_delay()
                self._schedule_event(op, delay, IoError.BADF.code, 0)
                return
            if len(self._fds[idx].dgram_queue) == 0:
                self._fds[idx].recv_waiters.append(
                    _SimRecvWaiter(op, buf, length)
                )
                return
            var dgram = self._fds[idx].dgram_queue[0].copy()
            for i in range(1, len(self._fds[idx].dgram_queue)):
                self._fds[idx].dgram_queue[i - 1] = (
                    self._fds[idx].dgram_queue[i].copy()
                )
            _ = self._fds[idx].dgram_queue.pop()
            var copied = (
                len(dgram.data) if len(dgram.data) <= length else length
            )
            for i in range(copied):
                buf[unsafe_offset=i] = dgram.data[i]
            var delay = self._sample_delay()
            self._schedule_event(op, delay, Int32(copied), 0)
            return

        if (
            idx >= 0
            and idx < len(self._fds)
            and (
                _is_stream_kind(self._fds[idx].kind)
                or self._fds[idx].kind == _SIM_FD_PIPE
            )
        ):
            if self._fds[idx].closed:
                var delay = self._sample_delay()
                self._schedule_event(op, delay, IoError.BADF.code, 0)
                return
            if (
                _is_stream_kind(self._fds[idx].kind)
                and self.faults.has_fault(FAULT_RESET)
                and self.rng.chance_pct(self.faults.reset_pct)
            ):
                self._fds[idx].peer_closed = True
                var delay = self._sample_delay()
                self.flight.record(
                    self.virtual_now_ns,
                    FLIGHT_FAULT,
                    fd,
                    IoError.CONNRESET.code,
                )
                self._schedule_event(op, delay, IoError.CONNRESET.code, 0)
                return
            if self._fds[idx].rd_closed:
                var delay = self._sample_delay()
                self._schedule_event(op, delay, 0, 0)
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
                self._drain_send_waiters(idx)
            var delay = self._sample_delay()
            self._schedule_event(op, delay, Int32(n), 0)
            return

        var delay = self._sample_delay()
        if self.strict_badf:
            self._schedule_event(op, delay, IoError.BADF.code, 0)
            return
        var actual = self._apply_short_len(length)
        for i in range(actual):
            buf[unsafe_offset=i] = UInt8((i + Int(fd)) & 0xFF)
        self._schedule_event(op, delay, Int32(actual), 0)

    def submit_recv_buffered(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        bgid: UInt16,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.RECV_BUFFERED
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1

        if self.faults.has_fault(FAULT_ENOBUFS) and self.rng.chance_pct(
            self.faults.enobufs_pct
        ):
            var delay = self._sample_delay()
            self._schedule_event(op, delay, IoError.NO_BUFS.code, 0)
            return

        var idx = Int(fd)
        if (
            idx >= 0
            and idx < len(self._fds)
            and (
                _is_stream_kind(self._fds[idx].kind)
                or self._fds[idx].kind == _SIM_FD_PIPE
            )
        ):
            if self._fds[idx].closed:
                var delay = self._sample_delay()
                self._schedule_event(op, delay, IoError.BADF.code, 0)
                return
            if self._fds[idx].rd_closed:
                var delay = self._sample_delay()
                self._schedule_event(op, delay, 0, 0)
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
            self._drain_send_waiters(idx)
            return

        if self.strict_badf:
            var delay = self._sample_delay()
            self._schedule_event(op, delay, IoError.BADF.code, 0)
            return

        var bid_opt = self._alloc_bid()
        guard case .some(bid) = bid_opt else:
            var delay = self._sample_delay()
            self._schedule_event(op, delay, IoError.NO_BUFS.code, 0)
            return

        var dst = self.buf_ptr(bid)
        var max_sz = 64 if self._buf_size >= 64 else self._buf_size
        var actual = self._apply_short_len(max_sz)
        for i in range(actual):
            dst[unsafe_offset=i] = UInt8((i + Int(bid)) & 0xFF)
        if actual <= 0:
            var b = Int(bid) & self._buf_mask
            self._buf_in_pool.unsafe_ptr().unsafe_offset(b)[] = True
            self.kernel_done.unsafe_ptr().unsafe_offset(b)[] = True
            var delay = self._sample_delay()
            self._schedule_event(op, delay, Int32(actual), 0)
            return

        var inc_more = self.faults.has_fault(
            FAULT_BUF_INC
        ) and self.rng.chance_pct(self.faults.buf_inc_pct)
        self.kernel_done.unsafe_ptr().unsafe_offset(
            Int(bid) & self._buf_mask
        )[] = not inc_more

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

    def _deliver_udp_payload(
        mut self,
        src_fd: Int32,
        dst_port: UInt16,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        length: Int,
    ):
        var src_idx = Int(src_fd)
        var src_port = self._fds[src_idx].port
        if src_port == 0:
            src_port = self._alloc_ephemeral_port(_SIM_FD_UDP)
            self._fds[src_idx].port = src_port
        if self.is_blackholed(src_fd):
            self._udp_dropped_count += 1
            return
        if self.faults.has_fault(FAULT_UDP_LOSS) and self.rng.chance_pct(
            self.faults.udp_loss_pct
        ):
            self._udp_dropped_count += 1
            self.flight.record(
                self.virtual_now_ns, FLIGHT_FAULT, src_fd, Int32(dst_port), 1
            )
            return
        var target_idx = self._find_udp_fd_by_port(dst_port)
        if target_idx < 0:
            return
        if self.is_partitioned(src_fd, Int32(target_idx)):
            self._udp_dropped_count += 1
            return
        var payload = List[UInt8](capacity=length)
        for i in range(length):
            payload.append(buf[unsafe_offset=i])
        var dup = self.faults.has_fault(FAULT_UDP_DUP) and self.rng.chance_pct(
            self.faults.udp_dup_pct
        )
        if dup:
            self._udp_duplicated_count += 1
            var dup_copy = payload.copy()
            self.push_udp_datagram(Int32(target_idx), Span(payload), src_port)
            self.push_udp_datagram(Int32(target_idx), Span(dup_copy), src_port)
        else:
            self.push_udp_datagram(Int32(target_idx), Span(payload), src_port)

    def submit_send(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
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
        self.flight.record(self.virtual_now_ns, FLIGHT_SEND, fd, Int32(length))

        if self.faults.has_fault(FAULT_ENOBUFS) and self.rng.chance_pct(
            self.faults.enobufs_pct
        ):
            var delay = self._sample_delay()
            self.flight.record(
                self.virtual_now_ns, FLIGHT_FAULT, fd, IoError.NO_BUFS.code
            )
            self._schedule_event(op, delay, IoError.NO_BUFS.code, 0)
            return

        var idx = Int(fd)
        if (
            idx >= 0
            and idx < len(self._fds)
            and self._fds[idx].kind == _SIM_FD_UDP
        ):
            if self._fds[idx].closed:
                var delay = self._sample_delay()
                self._schedule_event(op, delay, IoError.BADF.code, 0)
                return
            var target_port = self._fds[idx].connected_udp_port
            if target_port == 0:
                var delay = self._sample_delay()
                self._schedule_event(op, delay, IoError.NOTCONN.code, 0)
                return
            self._deliver_udp_payload(fd, target_port, buf, length)
            var delay = self._sample_delay()
            self._schedule_event(op, delay, Int32(length), 0)
            return

        var sent = self._apply_short_len(length)
        if (
            idx >= 0
            and idx < len(self._fds)
            and (
                _is_stream_kind(self._fds[idx].kind)
                or self._fds[idx].kind == _SIM_FD_PIPE
            )
        ):
            if self._fds[idx].closed:
                var delay = self._sample_delay()
                self._schedule_event(op, delay, IoError.BADF.code, 0)
                return
            if (
                _is_stream_kind(self._fds[idx].kind)
                and self.faults.has_fault(FAULT_RESET)
                and self.rng.chance_pct(self.faults.reset_pct)
            ):
                self._fds[idx].peer_closed = True
                var delay = self._sample_delay()
                self.flight.record(
                    self.virtual_now_ns,
                    FLIGHT_FAULT,
                    fd,
                    IoError.CONNRESET.code,
                )
                self._schedule_event(op, delay, IoError.CONNRESET.code, 0)
                return
            if self._fds[idx].wr_closed or self._fds[idx].peer_rd_closed:
                var delay = self._sample_delay()
                self._schedule_event(op, delay, IoError.PIPE.code, 0)
                return
            var peer = Int(self._fds[idx].peer_fd)
            if peer >= 0 and peer < len(self._fds):
                var blackholed = self.is_blackholed(fd) or self.is_partitioned(
                    fd, Int32(peer)
                )
                if not blackholed:
                    var cap = self._effective_rx_cap(peer)
                    if cap > 0 and sent > 0:
                        var free_space = cap - len(self._fds[peer].rx_buf)
                        if free_space <= 0:
                            # Park sender until peer drains rx_buf (bounded backpressure).
                            self._fds[peer].send_waiters.append(
                                _SimSendWaiter(op, fd, buf, length, is_zc)
                            )
                            return
                        if sent > free_space:
                            sent = free_space
                    for i in range(sent):
                        self._fds[peer].rx_buf.append(buf[unsafe_offset=i])
                    self._drain_recv_waiters(peer)
        elif self.strict_badf:
            var delay = self._sample_delay()
            self._schedule_event(op, delay, IoError.BADF.code, 0)
            return

        var delay = self._sample_delay()
        if is_zc and (
            not self.faults.has_fault(FAULT_DELAYED_NOTIF)
            or self.faults.delayed_notif_pct == 0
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

    def submit_recv_from(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        """Virtual UDP `recvmsg` pulling from `dgram_queue` (or parking until arrival).
        """
        op[].op_kind = OpKind.RECV_FROM
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        self.flight.record(self.virtual_now_ns, FLIGHT_RECV_FROM, fd, 0)
        var dontwait = _sim_msghdr_take_dontwait(msg)

        if self.faults.has_fault(FAULT_ENOBUFS) and self.rng.chance_pct(
            self.faults.enobufs_pct
        ):
            var delay = UInt64(0) if dontwait else self._sample_delay()
            self._schedule_event(op, delay, IoError.NO_BUFS.code, 0)
            return

        var idx = Int(fd)
        if (
            idx < 0
            or idx >= len(self._fds)
            or self._fds[idx].closed
            or self._fds[idx].kind != _SIM_FD_UDP
        ):
            var delay = UInt64(0) if dontwait else self._sample_delay()
            self._schedule_event(op, delay, IoError.BADF.code, 0)
            return

        if len(self._fds[idx].dgram_queue) == 0:
            if dontwait:
                self._schedule_event(op, UInt64(0), IoError.AGAIN.code, 0)
                return
            self._fds[idx].recv_from_waiters.append(_SimRecvFromWaiter(op, msg))
            return

        var dgram = self._fds[idx].dgram_queue[0].copy()
        for i in range(1, len(self._fds[idx].dgram_queue)):
            self._fds[idx].dgram_queue[i - 1] = (
                self._fds[idx].dgram_queue[i].copy()
            )
        _ = self._fds[idx].dgram_queue.pop()

        var buf_len = _sim_msghdr_iov_buf_len(msg)
        var copied = 0
        if case .some(dst_ptr) = buf_len[0]:
            var cap = buf_len[1]
            copied = len(dgram.data) if len(dgram.data) <= cap else cap
            var byte_ptr = dst_ptr.unsafe_bitcast[UInt8]()
            for i in range(copied):
                byte_ptr[unsafe_offset=i] = dgram.data[i]
        _sim_msghdr_write_src(
            msg,
            self._fds[idx].family == Int32(AF_INET6),
            dgram.src_ip,
            dgram.src_port,
        )
        var delay = UInt64(0) if dontwait else self._sample_delay()
        self._schedule_event(op, delay, Int32(copied), 0)

    def submit_send_to(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        """Virtual UDP `sendmsg` delivering datagram with loss/dup/reorder/partition faults.
        """
        op[].op_kind = OpKind.SEND_TO
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1

        if self.faults.has_fault(FAULT_ENOBUFS) and self.rng.chance_pct(
            self.faults.enobufs_pct
        ):
            var delay = self._sample_delay()
            self._schedule_event(op, delay, IoError.NO_BUFS.code, 0)
            return

        var idx = Int(fd)
        if (
            idx < 0
            or idx >= len(self._fds)
            or self._fds[idx].closed
            or self._fds[idx].kind != _SIM_FD_UDP
        ):
            var delay = self._sample_delay()
            self._schedule_event(op, delay, IoError.BADF.code, 0)
            return

        var dst_ip_port = _sim_msghdr_dst_ipv4_port(msg)
        var dst_port = dst_ip_port[1]
        var buf_len = _sim_msghdr_iov_buf_len(msg)
        var length = buf_len[1]
        self.flight.record(
            self.virtual_now_ns,
            FLIGHT_SEND_TO,
            fd,
            Int32(length),
            UInt32(dst_port),
        )
        if case .some(src_ptr) = buf_len[0]:
            self._deliver_udp_payload(
                fd,
                dst_port,
                src_ptr.unsafe_bitcast[UInt8]()
                .unsafe_mut_cast[False]()
                .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                length,
            )
        var delay = self._sample_delay()
        self._schedule_event(op, delay, Int32(length), 0)

    def submit_pipe_read(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        len: Int,
        mut worker: WorkerHandle,
    ):
        self.submit_recv(op, fd, buf, len, worker)

    def submit_pipe_write(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        len: Int,
        mut worker: WorkerHandle,
    ):
        self.submit_send(op, fd, buf, len, worker)

    def submit_writev(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
        iovcnt: Int,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.SEND
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        if iovcnt < 0:
            var delay = self._sample_delay()
            self._schedule_event(op, delay, IoError.INVAL.code, 0)
            return
        var total = 0
        for v in range(Int(iovcnt)):
            total += Int(iov[unsafe_offset=v].iov_len)
        self.flight.record(self.virtual_now_ns, FLIGHT_SEND, fd, Int32(total))

        if self.faults.has_fault(FAULT_ENOBUFS) and self.rng.chance_pct(
            self.faults.enobufs_pct
        ):
            var delay = self._sample_delay()
            self.flight.record(
                self.virtual_now_ns, FLIGHT_FAULT, fd, IoError.NO_BUFS.code
            )
            self._schedule_event(op, delay, IoError.NO_BUFS.code, 0)
            return

        var idx = Int(fd)
        var sent = self._apply_short_len(total)
        if (
            idx >= 0
            and idx < len(self._fds)
            and (
                _is_stream_kind(self._fds[idx].kind)
                or self._fds[idx].kind == _SIM_FD_PIPE
            )
        ):
            if self._fds[idx].closed:
                var delay = self._sample_delay()
                self._schedule_event(op, delay, IoError.BADF.code, 0)
                return
            if (
                _is_stream_kind(self._fds[idx].kind)
                and self.faults.has_fault(FAULT_RESET)
                and self.rng.chance_pct(self.faults.reset_pct)
            ):
                self._fds[idx].peer_closed = True
                var delay = self._sample_delay()
                self.flight.record(
                    self.virtual_now_ns,
                    FLIGHT_FAULT,
                    fd,
                    IoError.CONNRESET.code,
                )
                self._schedule_event(op, delay, IoError.CONNRESET.code, 0)
                return
            if self._fds[idx].wr_closed or self._fds[idx].peer_rd_closed:
                var delay = self._sample_delay()
                self._schedule_event(op, delay, IoError.PIPE.code, 0)
                return
            var peer = Int(self._fds[idx].peer_fd)
            if peer >= 0 and peer < len(self._fds):
                var blackholed = self.is_blackholed(fd) or self.is_partitioned(
                    fd, Int32(peer)
                )
                if not blackholed:
                    var cap = self._effective_rx_cap(peer)
                    if cap > 0 and sent > 0:
                        var free_space = cap - len(self._fds[peer].rx_buf)
                        if free_space <= 0:
                            self._fds[peer].send_waiters.append(
                                _SimSendWaiter(op, fd, iov, Int(iovcnt))
                            )
                            return
                        if sent > free_space:
                            sent = free_space
                    var rem_send = sent
                    for v in range(Int(iovcnt)):
                        if rem_send <= 0:
                            break
                        var vbase = iov[unsafe_offset=v].iov_base
                        var vlen = Int(iov[unsafe_offset=v].iov_len)
                        var take = vlen if vlen <= rem_send else rem_send
                        if vbase:
                            var src_p = ImmPointer[
                                UInt8, ImmUnsafeUntrackedOrigin
                            ](unsafe_from_address=Int(vbase.value()))
                            for i in range(take):
                                self._fds[peer].rx_buf.append(
                                    src_p[unsafe_offset=i]
                                )
                        rem_send -= take
                    self._drain_recv_waiters(peer)
        elif self.strict_badf:
            var delay = self._sample_delay()
            self._schedule_event(op, delay, IoError.BADF.code, 0)
            return

        var delay = self._sample_delay()
        self._schedule_event(op, delay, Int32(sent), 0)

    def submit_readv(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        iov: MutPointer[iovec, MutUnsafeUntrackedOrigin],
        iovcnt: Int,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.RECV
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        if iovcnt < 0:
            var delay = self._sample_delay()
            self._schedule_event(op, delay, IoError.INVAL.code, 0)
            return
        var total = 0
        for v in range(Int(iovcnt)):
            total += Int(iov[unsafe_offset=v].iov_len)
        self.flight.record(self.virtual_now_ns, FLIGHT_RECV, fd, Int32(total))

        if self.faults.has_fault(FAULT_ENOBUFS) and self.rng.chance_pct(
            self.faults.enobufs_pct
        ):
            var delay = self._sample_delay()
            self.flight.record(
                self.virtual_now_ns, FLIGHT_FAULT, fd, IoError.NO_BUFS.code
            )
            self._schedule_event(op, delay, IoError.NO_BUFS.code, 0)
            return

        var idx = Int(fd)
        if (
            idx >= 0
            and idx < len(self._fds)
            and (
                _is_stream_kind(self._fds[idx].kind)
                or self._fds[idx].kind == _SIM_FD_PIPE
            )
        ):
            if self._fds[idx].closed:
                var delay = self._sample_delay()
                self._schedule_event(op, delay, IoError.BADF.code, 0)
                return
            if (
                _is_stream_kind(self._fds[idx].kind)
                and self.faults.has_fault(FAULT_RESET)
                and self.rng.chance_pct(self.faults.reset_pct)
            ):
                self._fds[idx].peer_closed = True
                var delay = self._sample_delay()
                self.flight.record(
                    self.virtual_now_ns,
                    FLIGHT_FAULT,
                    fd,
                    IoError.CONNRESET.code,
                )
                self._schedule_event(op, delay, IoError.CONNRESET.code, 0)
                return
            if self._fds[idx].rd_closed:
                var delay = self._sample_delay()
                self._schedule_event(op, delay, 0, 0)
                return
            var avail = len(self._fds[idx].rx_buf)
            if avail == 0:
                if self._fds[idx].peer_closed:
                    var delay = self._sample_delay()
                    self._schedule_event(op, delay, 0, 0)
                    return
                self._fds[idx].recv_waiters.append(
                    _SimRecvWaiter(op, iov, Int(iovcnt))
                )
                return
            var n = self._apply_short_len(total if total <= avail else avail)
            var rx_off = 0
            for v in range(Int(iovcnt)):
                if rx_off >= n:
                    break
                var vbase = iov[unsafe_offset=v].iov_base
                var vlen = Int(iov[unsafe_offset=v].iov_len)
                var take = vlen if vlen <= (n - rx_off) else (n - rx_off)
                if vbase:
                    var dst_p = MutPointer[UInt8, MutUnsafeUntrackedOrigin](
                        unsafe_from_address=Int(vbase.value())
                    )
                    for i in range(take):
                        dst_p[unsafe_offset=i] = self._fds[idx].rx_buf[
                            rx_off + i
                        ]
                rx_off += take
            if n > 0:
                var rem = avail - n
                for i in range(rem):
                    self._fds[idx].rx_buf[i] = self._fds[idx].rx_buf[n + i]
                for _ in range(n):
                    _ = self._fds[idx].rx_buf.pop()
                self._drain_send_waiters(idx)
            var delay = self._sample_delay()
            self._schedule_event(op, delay, Int32(n), 0)
            return

        var delay = self._sample_delay()
        if self.strict_badf:
            self._schedule_event(op, delay, IoError.BADF.code, 0)
            return
        var actual = self._apply_short_len(total)
        var off = 0
        for v in range(Int(iovcnt)):
            if off >= actual:
                break
            var vbase = iov[unsafe_offset=v].iov_base
            var vlen = Int(iov[unsafe_offset=v].iov_len)
            var take = vlen if vlen <= (actual - off) else (actual - off)
            if vbase:
                var dst_p = MutPointer[UInt8, MutUnsafeUntrackedOrigin](
                    unsafe_from_address=Int(vbase.value())
                )
                for i in range(take):
                    dst_p[unsafe_offset=i] = UInt8((off + i + Int(fd)) & 0xFF)
            off += take
        self._schedule_event(op, delay, Int32(actual), 0)

    def submit_proc_exit(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        pid: Int32,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.POLL
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        var delay = self._sample_delay()
        self._schedule_event(op, delay, IoError.NOT_SUPPORTED.code, 0)

    def submit_connect(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        addr_ptr: ImmOpaquePointer[ImmUnsafeUntrackedOrigin],
        addr_len: UInt32,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.CONNECT
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        self.flight.record(self.virtual_now_ns, FLIGHT_CONNECT, fd, 0)
        var idx = Int(fd)
        var delay = self._sample_delay()
        if self.faults.has_fault(FAULT_CONNECT_FAIL) and self.rng.chance_pct(
            self.faults.connect_fail_pct
        ):
            self.flight.record(
                self.virtual_now_ns, FLIGHT_FAULT, fd, IoError.CONNREFUSED.code
            )
            self._schedule_event(op, delay, IoError.CONNREFUSED.code, 0)
            return
        if idx >= 0 and idx < len(self._fds) and not self._fds[idx].closed:
            if self._fds[idx].kind == _SIM_FD_UDP:
                var dst = _sim_sockaddr_ipv4_port(addr_ptr, addr_len)
                if self._fds[idx].port == 0:
                    self._fds[idx].port = self._alloc_ephemeral_port(
                        _SIM_FD_UDP
                    )
                self._fds[idx].connected_udp_ip = dst[0]
                self._fds[idx].connected_udp_port = dst[1]
                self._schedule_event(op, delay, 0, 0)
                return
            if _is_stream_kind(self._fds[idx].kind):
                self._schedule_event(op, delay, 0, 0)
                return
        if self.strict_badf:
            self._schedule_event(op, delay, IoError.BADF.code, 0)
            return
        self._schedule_event(op, delay, 0, 0)

    def submit_file_read(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.READ_AT
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        self.flight.record(self.virtual_now_ns, FLIGHT_FREAD, fd, Int32(length))
        if self.faults.has_fault(FAULT_EIO) and self.rng.chance_pct(
            self.faults.eio_pct
        ):
            var delay = self._sample_delay()
            self.flight.record(
                self.virtual_now_ns, FLIGHT_FAULT, fd, IoError.IO.code
            )
            self._schedule_event(op, delay, IoError.IO.code, 0)
            return
        var idx = Int(fd)
        var actual = 0
        if (
            idx >= 0
            and idx < len(self._fds)
            and self._fds[idx].kind == _SIM_FD_FILE
            and not self._fds[idx].closed
        ):
            var off = Int(offset)
            var vidx = self._fds[idx].vfile_idx
            if vidx >= 0 and vidx < len(self._vfiles):
                var fsize = len(self._vfiles[vidx].dirty_data)
                if off >= 0 and off < fsize:
                    var avail = fsize - off
                    var want = self._apply_short_len(length)
                    actual = want if want <= avail else avail
                    for i in range(actual):
                        buf[unsafe_offset=i] = self._vfiles[vidx].dirty_data[
                            off + i
                        ]
            else:
                var fsize = len(self._fds[idx].disk_buf)
                if off >= 0 and off < fsize:
                    var avail = fsize - off
                    var want = self._apply_short_len(length)
                    actual = want if want <= avail else avail
                    for i in range(actual):
                        buf[unsafe_offset=i] = self._fds[idx].disk_buf[off + i]
        elif self.strict_badf:
            var delay = self._sample_delay()
            self._schedule_event(op, delay, IoError.BADF.code, 0)
            return
        else:
            actual = self._apply_short_len(length)
            for i in range(actual):
                buf[unsafe_offset=i] = UInt8((i + Int(offset)) & 0xFF)
        var delay = self._sample_delay()
        self._schedule_event(op, delay, Int32(actual), 0)

    def submit_file_write(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        length: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.WRITE_AT
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        self.flight.record(
            self.virtual_now_ns, FLIGHT_FWRITE, fd, Int32(length)
        )
        if self.faults.has_fault(FAULT_ENOSPC) and self.rng.chance_pct(
            self.faults.enospc_pct
        ):
            var delay = self._sample_delay()
            self.flight.record(
                self.virtual_now_ns, FLIGHT_FAULT, fd, SIM_ERR_NOSPC.code
            )
            self._schedule_event(op, delay, SIM_ERR_NOSPC.code, 0)
            return
        if self.faults.has_fault(FAULT_EIO) and self.rng.chance_pct(
            self.faults.eio_pct
        ):
            var delay = self._sample_delay()
            self.flight.record(
                self.virtual_now_ns, FLIGHT_FAULT, fd, IoError.IO.code
            )
            self._schedule_event(op, delay, IoError.IO.code, 0)
            return

        var written = self._apply_short_len(length)
        var idx = Int(fd)
        if (
            idx >= 0
            and idx < len(self._fds)
            and self._fds[idx].kind == _SIM_FD_FILE
            and not self._fds[idx].closed
        ):
            var off = Int(offset)
            if off < 0:
                off = 0
            var needed = off + written
            var vidx = self._fds[idx].vfile_idx
            if vidx >= 0 and vidx < len(self._vfiles):
                if needed > len(self._vfiles[vidx].dirty_data):
                    self._vfiles[vidx].dirty_data.resize(needed, UInt8(0))
                for i in range(written):
                    self._vfiles[vidx].dirty_data[off + i] = buf[
                        unsafe_offset=i
                    ]
                self._vfiles[vidx].has_dirty = True
                self._vfiles[vidx].last_write_off = off
                self._vfiles[vidx].last_write_len = written
            else:
                if needed > len(self._fds[idx].disk_buf):
                    self._fds[idx].disk_buf.resize(needed, UInt8(0))
                for i in range(written):
                    self._fds[idx].disk_buf[off + i] = buf[unsafe_offset=i]
                self._fds[idx].disk_has_dirty = True
                self._fds[idx].disk_last_write_off = off
                self._fds[idx].disk_last_write_len = written
        elif self.strict_badf:
            var delay = self._sample_delay()
            self._schedule_event(op, delay, IoError.BADF.code, 0)
            return
        var delay = self._sample_delay()
        self._schedule_event(op, delay, Int32(written), 0)

    def submit_fsync(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        full_sync: Bool,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.FSYNC
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        self.flight.record(
            self.virtual_now_ns,
            FLIGHT_FSYNC,
            fd,
            Int32(1 if full_sync else 0),
        )
        var idx = Int(fd)
        var delay = self._sample_delay()
        if self.faults.has_fault(FAULT_EIO) and self.rng.chance_pct(
            self.faults.eio_pct
        ):
            self.flight.record(
                self.virtual_now_ns, FLIGHT_FAULT, fd, IoError.IO.code
            )
            self._schedule_event(op, delay, IoError.IO.code, 0)
            return
        if self.strict_badf and (
            idx < 0
            or idx >= len(self._fds)
            or self._fds[idx].closed
            or self._fds[idx].kind != _SIM_FD_FILE
        ):
            self._schedule_event(op, delay, IoError.BADF.code, 0)
            return
        if (
            idx >= 0
            and idx < len(self._fds)
            and self._fds[idx].kind == _SIM_FD_FILE
            and not self._fds[idx].closed
        ):
            var vidx = self._fds[idx].vfile_idx
            if vidx >= 0 and vidx < len(self._vfiles):
                self._vfiles[vidx].durable_data = self._vfiles[
                    vidx
                ].dirty_data.copy()
                self._vfiles[vidx].has_dirty = False
                self._vfiles[vidx].last_write_len = 0
                self._vfiles[vidx].synced_count += 1
            else:
                self._fds[idx].durable_disk_buf = self._fds[idx].disk_buf.copy()
                self._fds[idx].disk_has_dirty = False
                self._fds[idx].disk_last_write_len = 0
        self._schedule_event(op, delay, 0, 0)

    def submit_blocking(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        work_fn: BlockingWorkFn,
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        var rc = work_fn(ctx)
        var delay = self._sample_delay()
        self._schedule_event(op, delay, rc, 0)

    def submit_openat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        flags: Int32,
        mode: Int32,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        var delay = self._sample_delay()
        var path = _sim_cstr_to_string(path_cstr)
        try:
            var fd = self.virtual_file_open(path, c_int(flags), c_int(mode))
            self._schedule_event(op, delay, fd, 0)
        except err:
            self._schedule_event(op, delay, err.code, 0)

    def submit_statx(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        follow_symlinks: Bool,
        stat_buf: MutPointer[ProactorStatBuf, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        var delay = self._sample_delay()
        var raw_path = _sim_cstr_to_string(path_cstr)
        var norm = _sim_normalize_path(raw_path)
        if follow_symlinks:
            try:
                norm = self.canonicalize_sim_path(raw_path)
            except err:
                self._schedule_event(op, delay, err.code, 0)
                return
        if norm == "/":
            stat_buf[].norm = ProactorFileStat(
                S_IFDIR | UInt32(0o755), 0, UInt64(1), 0, 0
            )
            stat_buf[].has_norm = True
            self._schedule_event(op, delay, 0, 0)
            return
        var vidx = self._find_vfile(norm)
        if vidx < 0:
            self._schedule_event(op, delay, IoError.NOENT.code, 0)
            return
        var sz = Int64(len(self._vfiles[vidx].dirty_data))
        var mt = self._vfiles[vidx].mtime_ns
        stat_buf[].norm = ProactorFileStat(
            self._vfiles[vidx].mode,
            sz,
            UInt64(vidx + 2),
            mt // Int64(1_000_000_000),
            mt % Int64(1_000_000_000),
        )
        stat_buf[].has_norm = True
        self._schedule_event(op, delay, 0, 0)

    def try_recv(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
    ) -> Int32:
        """Non-blocking deterministic recv probe on a virtual stream/pipe FD."""
        var idx = Int(fd)
        if (
            idx < 0
            or idx >= len(self._fds)
            or self._fds[idx].closed
            or (
                not _is_stream_kind(self._fds[idx].kind)
                and self._fds[idx].kind != _SIM_FD_PIPE
            )
        ):
            return IoError.BADF.code
        if length <= 0:
            return Int32(0)
        if self._fds[idx].rd_closed:
            return Int32(0)
        var avail = len(self._fds[idx].rx_buf)
        if avail > 0:
            var n = length if length <= avail else avail
            for i in range(n):
                buf[unsafe_offset=i] = self._fds[idx].rx_buf[i]
            var rem = avail - n
            for i in range(rem):
                self._fds[idx].rx_buf[i] = self._fds[idx].rx_buf[n + i]
            for _ in range(n):
                _ = self._fds[idx].rx_buf.pop()
            self._drain_send_waiters(idx)
            return Int32(n)
        if self._fds[idx].peer_closed:
            return Int32(0)
        return IoError.AGAIN.code

    def submit_poll_fd(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        events: Int16,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.POLL
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        var idx = Int(fd)
        var delay = self._sample_delay()
        if idx < 0 or idx >= len(self._fds) or self._fds[idx].closed:
            self._schedule_event(op, delay, IoError.BADF.code, 0)
            return
        var want_read = (events & POLLIN) != 0
        var want_write = (events & POLLOUT) != 0
        if not want_read and not want_write:
            self._schedule_event(op, delay, IoError.INVAL.code, 0)
            return
        if want_read:
            if (
                len(self._fds[idx].rx_buf) > 0
                or self._fds[idx].peer_closed
                or self._fds[idx].rd_closed
            ):
                self._schedule_event(op, delay, Int32(0), 0)
                return
            self._fds[idx].poll_read_waiters.append(op)
            return
        # POLLOUT
        if self._fds[idx].wr_closed or self._fds[idx].peer_closed:
            self._schedule_event(op, delay, Int32(0), 0)
            return
        var peer = Int(self._fds[idx].peer_fd)
        if peer >= 0 and peer < len(self._fds):
            var cap = self._effective_rx_cap(peer)
            if cap > 0 and len(self._fds[peer].rx_buf) >= cap:
                self._fds[peer].poll_write_waiters.append(op)
                return
        self._schedule_event(op, delay, Int32(0), 0)

    def submit_fstat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        stat_buf: MutPointer[ProactorStatBuf, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        var delay = self._sample_delay()
        var idx = Int(fd)
        if (
            idx < 0
            or idx >= len(self._fds)
            or self._fds[idx].closed
            or self._fds[idx].kind != _SIM_FD_FILE
        ):
            self._schedule_event(op, delay, IoError.BADF.code, 0)
            return
        var vidx = self._fds[idx].vfile_idx
        if vidx == -2:
            stat_buf[].norm = ProactorFileStat(
                S_IFDIR | UInt32(0o755), 0, UInt64(1), 0, 0
            )
            stat_buf[].has_norm = True
            self._schedule_event(op, delay, 0, 0)
            return
        if vidx >= 0 and vidx < len(self._vfiles):
            var sz = Int64(len(self._vfiles[vidx].dirty_data))
            var mt = self._vfiles[vidx].mtime_ns
            stat_buf[].norm = ProactorFileStat(
                self._vfiles[vidx].mode,
                sz,
                UInt64(vidx + 2),
                mt // Int64(1_000_000_000),
                mt % Int64(1_000_000_000),
            )
            stat_buf[].has_norm = True
            self._schedule_event(op, delay, 0, 0)
            return
        var sz = Int64(len(self._fds[idx].disk_buf))
        stat_buf[].norm = ProactorFileStat(
            S_IFREG | UInt32(0o644), sz, UInt64(idx + 1000), 0, 0
        )
        stat_buf[].has_norm = True
        self._schedule_event(op, delay, 0, 0)

    def virtual_file_open_at(
        mut self,
        dirfd: Int32,
        rel_path: String,
        flags: c_int,
        mode: c_int = 0o644,
    ) raises IoError -> Int32:
        """Opens a virtual file or directory relative to `dirfd` (supports `O_NOFOLLOW`/`O_DIRECTORY`).
        """
        var full_path: String
        var rb = rel_path.as_bytes()
        if len(rb) == 0:
            raise IoError.NOENT
        if (len(rb) > 0 and rb[0] == UInt8(ord("/"))) or c_int(
            dirfd
        ) == AT_FDCWD:
            full_path = _sim_resolve_segments(rel_path)
        else:
            var didx = Int(dirfd)
            if (
                didx < 0
                or didx >= len(self._fds)
                or self._fds[didx].closed
                or not self._fds[didx].is_dir_fd
            ):
                raise IoError.NOTDIR
            var base = String("/")
            var dv = self._fds[didx].vfile_idx
            if dv >= 0 and dv < len(self._vfiles):
                base = self._vfiles[dv].path
            full_path = _sim_resolve_segments(_sim_join_paths(base, rel_path))

        var norm = _sim_normalize_path(full_path)
        var want_dir = (flags & O_DIRECTORY) != c_int(0)
        var no_follow = (flags & O_NOFOLLOW) != c_int(0)
        var create_excl = ((flags & O_CREAT) != c_int(0)) and (
            (flags & O_EXCL) != c_int(0)
        )

        if norm == "/":
            if create_excl:
                raise IoError.EXIST
            if not want_dir and (flags & O_CREAT) != c_int(0):
                raise IoError.ISDIR
            var fd = Int32(len(self._fds))
            self._fds.append(
                _SimFdEntry(
                    kind=_SIM_FD_FILE,
                    peer_fd=-1,
                    port=0,
                    vfile_idx=-2,
                    is_dir_fd=True,
                )
            )
            return fd

        var vidx = self._find_vfile(norm)
        if vidx >= 0 and create_excl:
            raise IoError.EXIST
        if vidx >= 0 and (self._vfiles[vidx].mode & S_IFMT) == S_IFLNK:
            if no_follow:
                raise IoError.LOOP
            var resolved = self.canonicalize_sim_path(norm)
            norm = resolved
            if norm == "/":
                var fd = Int32(len(self._fds))
                self._fds.append(
                    _SimFdEntry(
                        kind=_SIM_FD_FILE,
                        peer_fd=-1,
                        port=0,
                        vfile_idx=-2,
                        is_dir_fd=True,
                    )
                )
                return fd
            vidx = self._find_vfile(norm)

        if vidx < 0:
            if want_dir or (flags & O_CREAT) == c_int(0):
                raise IoError.NOENT
            vidx = len(self._vfiles)
            self._vfiles.append(
                _SimVFile(
                    norm,
                    is_dir=False,
                    mode=S_IFREG | (UInt32(mode) & UInt32(0o777)),
                    mtime_ns=Int64(self.virtual_now_ns),
                )
            )
            var fd = Int32(len(self._fds))
            self._fds.append(
                _SimFdEntry(
                    kind=_SIM_FD_FILE, peer_fd=-1, port=0, vfile_idx=vidx
                )
            )
            return fd

        if self._vfiles[vidx].is_dir:
            if not want_dir and (flags & O_TRUNC) != c_int(0):
                raise IoError.ISDIR
            var fd = Int32(len(self._fds))
            self._fds.append(
                _SimFdEntry(
                    kind=_SIM_FD_FILE,
                    peer_fd=-1,
                    port=0,
                    vfile_idx=vidx,
                    is_dir_fd=True,
                )
            )
            return fd

        if want_dir:
            raise IoError.NOTDIR
        if (flags & O_TRUNC) != c_int(0):
            self._vfiles[vidx].dirty_data.clear()
            self._vfiles[vidx].has_dirty = True
            self._vfiles[vidx].last_write_off = 0
            self._vfiles[vidx].last_write_len = 0
            self._vfiles[vidx].mtime_ns = Int64(self.virtual_now_ns)
        var fd = Int32(len(self._fds))
        self._fds.append(
            _SimFdEntry(kind=_SIM_FD_FILE, peer_fd=-1, port=0, vfile_idx=vidx)
        )
        return fd

    def submit_openat_dirfd(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        dirfd: Int32,
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        flags: Int32,
        mode: Int32,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        var delay = self._sample_delay()
        var path = _sim_cstr_to_string(path_cstr)
        try:
            var fd = self.virtual_file_open_at(
                dirfd, path, c_int(flags), c_int(mode)
            )
            self._schedule_event(op, delay, fd, 0)
        except err:
            self._schedule_event(op, delay, err.code, 0)

    def submit_mkdirat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        mode: Int32,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        var delay = self._sample_delay()
        var norm = _sim_normalize_path(_sim_cstr_to_string(path_cstr))
        if norm == "" or norm == "/" or self._find_vfile(norm) >= 0:
            self._schedule_event(op, delay, IoError.EXIST.code, 0)
            return
        self._vfiles.append(
            _SimVFile(
                norm,
                is_dir=True,
                mode=S_IFDIR | (UInt32(mode) & UInt32(0o777)),
                mtime_ns=Int64(self.virtual_now_ns),
            )
        )
        self._schedule_event(op, delay, 0, 0)

    def virtual_unlink_at(
        mut self, dirfd: Int32, rel_path: String, is_dir: Bool = False
    ) raises IoError:
        """Unlinks a virtual file or empty directory relative to `dirfd`."""
        var full_path: String
        var rb = rel_path.as_bytes()
        if len(rb) == 0:
            raise IoError.NOENT
        if (len(rb) > 0 and rb[0] == UInt8(ord("/"))) or c_int(
            dirfd
        ) == AT_FDCWD:
            full_path = _sim_resolve_segments(rel_path)
        else:
            var didx = Int(dirfd)
            if didx < 0 or didx >= len(self._fds) or self._fds[didx].closed:
                raise IoError.BADF
            if not self._fds[didx].is_dir_fd:
                raise IoError.NOTDIR
            var base = String("/")
            var dv = self._fds[didx].vfile_idx
            if dv >= 0 and dv < len(self._vfiles):
                base = self._vfiles[dv].path
            full_path = _sim_resolve_segments(_sim_join_paths(base, rel_path))
        var norm = _sim_normalize_path(full_path)
        var vidx = self._find_vfile(norm)
        if vidx < 0:
            raise IoError.NOENT
        if is_dir:
            if not self._vfiles[vidx].is_dir:
                raise _SIM_ERR_NOTDIR
            for i in range(len(self._vfiles)):
                if (
                    i != vidx
                    and not self._vfiles[i].deleted
                    and _sim_has_child_prefix(self._vfiles[i].path, norm)
                ):
                    raise _SIM_ERR_NOTEMPTY
        else:
            if self._vfiles[vidx].is_dir:
                raise _SIM_ERR_ISDIR
        self._vfiles[vidx].deleted = True

    def submit_unlinkat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        is_dir: Bool,
        mut worker: WorkerHandle,
    ):
        self.submit_unlinkat_dirfd(
            op, Int32(AT_FDCWD), path_cstr, is_dir, worker
        )

    def submit_unlinkat_dirfd(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        dirfd: Int32,
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        is_dir: Bool,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        var delay = self._sample_delay()
        var rel = _sim_cstr_to_string(path_cstr)
        try:
            self.virtual_unlink_at(dirfd, rel, is_dir)
            self._schedule_event(op, delay, 0, 0)
        except err:
            self._schedule_event(op, delay, err.code, 0)

    def submit_renameat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        src_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        dst_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        var delay = self._sample_delay()
        var src_norm = _sim_normalize_path(_sim_cstr_to_string(src_cstr))
        var dst_norm = _sim_normalize_path(_sim_cstr_to_string(dst_cstr))
        var sidx = self._find_vfile(src_norm)
        if sidx < 0:
            self._schedule_event(op, delay, IoError.NOENT.code, 0)
            return
        if src_norm == dst_norm:
            self._schedule_event(op, delay, 0, 0)
            return
        var didx = self._find_vfile(dst_norm)
        if didx >= 0:
            if self._vfiles[sidx].is_dir and not self._vfiles[didx].is_dir:
                self._schedule_event(op, delay, _SIM_ERR_NOTDIR.code, 0)
                return
            if not self._vfiles[sidx].is_dir and self._vfiles[didx].is_dir:
                self._schedule_event(op, delay, _SIM_ERR_ISDIR.code, 0)
                return
            if self._vfiles[didx].is_dir:
                for i in range(len(self._vfiles)):
                    if (
                        i != didx
                        and not self._vfiles[i].deleted
                        and _sim_has_child_prefix(
                            self._vfiles[i].path, dst_norm
                        )
                    ):
                        self._schedule_event(
                            op, delay, _SIM_ERR_NOTEMPTY.code, 0
                        )
                        return
            self._vfiles[didx].deleted = True
        var was_dir = self._vfiles[sidx].is_dir
        self._vfiles[sidx].path = dst_norm
        self._vfiles[sidx].mtime_ns = Int64(self.virtual_now_ns)
        if was_dir:
            var src_len = len(src_norm.as_bytes())
            for i in range(len(self._vfiles)):
                if (
                    i != sidx
                    and not self._vfiles[i].deleted
                    and _sim_has_child_prefix(self._vfiles[i].path, src_norm)
                ):
                    var pb = self._vfiles[i].path.as_bytes()
                    var suffix = String(capacity_bytes=len(pb) - src_len)
                    for k in range(src_len, len(pb)):
                        suffix += chr(Int(pb[k]))
                    self._vfiles[i].path = dst_norm + suffix
        self._schedule_event(op, delay, 0, 0)

    def submit_ftruncate(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        size: Int64,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        var delay = self._sample_delay()
        if size < 0:
            self._schedule_event(op, delay, IoError.INVAL.code, 0)
            return
        var idx = Int(fd)
        if (
            idx < 0
            or idx >= len(self._fds)
            or self._fds[idx].kind != _SIM_FD_FILE
            or self._fds[idx].closed
        ):
            self._schedule_event(op, delay, IoError.BADF.code, 0)
            return
        var target = Int(size)
        var vidx = self._fds[idx].vfile_idx
        if vidx >= 0 and vidx < len(self._vfiles):
            self._vfiles[vidx].dirty_data.resize(target, UInt8(0))
            self._vfiles[vidx].has_dirty = True
            self._vfiles[vidx].last_write_off = 0
            self._vfiles[vidx].last_write_len = target
            self._vfiles[vidx].mtime_ns = Int64(self.virtual_now_ns)
        else:
            self._fds[idx].disk_buf.resize(target, UInt8(0))
            self._fds[idx].disk_has_dirty = True
            self._fds[idx].disk_last_write_off = 0
            self._fds[idx].disk_last_write_len = target
        self._schedule_event(op, delay, 0, 0)

    def submit_close(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.CLOSE
        op[].state = OpStateCode.SUBMITTED
        self._sq_pending += 1
        self.flight.record(self.virtual_now_ns, FLIGHT_CLOSE, fd, 0)
        var idx = Int(fd)
        var delay = self._sample_delay()
        if self.strict_badf and (
            idx < 0
            or idx >= len(self._fds)
            or self._fds[idx].closed
            or self._fds[idx].kind == _SIM_FD_CLOSED
        ):
            self._schedule_event(op, delay, IoError.BADF.code, 0)
            return
        self.close_fd(fd)
        self._schedule_event(op, delay, 0, 0)

    # ===-------------------------------------------------------------------===#
    # AsyncCancelSink: submit_cancel, harvest_completions, poll_and_wait
    # ===-------------------------------------------------------------------===#

    def submit_cancel(
        mut self,
        target_op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    ):
        """Injects `ASYNC_CANCEL` (with optional `cancel_race_pct` completion race).
        """
        var target_addr = UInt(Int(target_op))
        var raced_completion = self.faults.has_fault(
            FAULT_CANCEL_RACE
        ) and self.rng.chance_pct(self.faults.cancel_race_pct)
        self.flight.record(
            self.virtual_now_ns,
            FLIGHT_CANCEL,
            -1,
            Int32(1 if raced_completion else 0),
        )

        var i = len(self._pending) - 1
        while i >= 0:
            if UInt(Int(self._pending[i].op)) == target_addr:
                if self._pending[i].is_notif:
                    self._pending[i].deliver_at_ns = self.virtual_now_ns
                elif not raced_completion:
                    self._pending[i].res = IoError.CANCELED.code
                    self._pending[i].flags = 0
                    self._pending[i].deliver_at_ns = self.virtual_now_ns
                    if self._pending[i].has_bid:
                        var b = Int(self._pending[i].bid) & self._buf_mask
                        self.kernel_done.unsafe_ptr().unsafe_offset(b)[] = True
                        self._buf_in_pool.unsafe_ptr().unsafe_offset(b)[] = True
                        self._pending[i].has_bid = False
                        self._pending[i].inc_more = False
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
                    self._pending[i].deliver_at_ns = self.virtual_now_ns
            i -= 1

        # Also cancel parked waiters on virtual sockets/listeners/UDP immediately.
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

            var uj = len(self._fds[fidx].recv_from_waiters) - 1
            while uj >= 0:
                if (
                    UInt(Int(self._fds[fidx].recv_from_waiters[uj].op))
                    == target_addr
                ):
                    var w = self._fds[fidx].recv_from_waiters[uj].copy()
                    for k in range(
                        uj + 1, len(self._fds[fidx].recv_from_waiters)
                    ):
                        self._fds[fidx].recv_from_waiters[k - 1] = (
                            self._fds[fidx].recv_from_waiters[k].copy()
                        )
                    _ = self._fds[fidx].recv_from_waiters.pop()
                    self._schedule_event(
                        w.op, UInt64(0), IoError.CANCELED.code, 0
                    )
                uj -= 1

            var sj = len(self._fds[fidx].send_waiters) - 1
            while sj >= 0:
                if (
                    UInt(Int(self._fds[fidx].send_waiters[sj].op))
                    == target_addr
                ):
                    var sw = self._fds[fidx].send_waiters[sj].copy()
                    for k in range(sj + 1, len(self._fds[fidx].send_waiters)):
                        self._fds[fidx].send_waiters[k - 1] = (
                            self._fds[fidx].send_waiters[k].copy()
                        )
                    _ = self._fds[fidx].send_waiters.pop()
                    self._schedule_event(
                        sw.op, UInt64(0), IoError.CANCELED.code, 0
                    )
                sj -= 1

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

            var prj = len(self._fds[fidx].poll_read_waiters) - 1
            while prj >= 0:
                if (
                    UInt(Int(self._fds[fidx].poll_read_waiters[prj]))
                    == target_addr
                ):
                    var pop = self._fds[fidx].poll_read_waiters[prj]
                    for k in range(
                        prj + 1, len(self._fds[fidx].poll_read_waiters)
                    ):
                        self._fds[fidx].poll_read_waiters[k - 1] = self._fds[
                            fidx
                        ].poll_read_waiters[k]
                    _ = self._fds[fidx].poll_read_waiters.pop()
                    self._schedule_event(
                        pop, UInt64(0), IoError.CANCELED.code, 0
                    )
                prj -= 1

            var pwj = len(self._fds[fidx].poll_write_waiters) - 1
            while pwj >= 0:
                if (
                    UInt(Int(self._fds[fidx].poll_write_waiters[pwj]))
                    == target_addr
                ):
                    var pop = self._fds[fidx].poll_write_waiters[pwj]
                    for k in range(
                        pwj + 1, len(self._fds[fidx].poll_write_waiters)
                    ):
                        self._fds[fidx].poll_write_waiters[k - 1] = self._fds[
                            fidx
                        ].poll_write_waiters[k]
                    _ = self._fds[fidx].poll_write_waiters.pop()
                    self._schedule_event(
                        pop, UInt64(0), IoError.CANCELED.code, 0
                    )
                pwj -= 1

    def earliest_pending_time(self) -> Optional[UInt64]:
        """Returns the earliest `deliver_at_ns` among pending completions, or `None`.
        """
        if len(self._pending) == 0:
            return None
        var earliest = self._pending[0].deliver_at_ns
        for i in range(1, len(self._pending)):
            if self._pending[i].deliver_at_ns < earliest:
                earliest = self._pending[i].deliver_at_ns
        return Optional(earliest)

    def harvest_completions(
        mut self, max_events: Int, mut worker: WorkerHandle
    ) -> Int:
        """Dispatches up to `max_events` due completions (`deliver_at_ns <= virtual_now_ns`).
        """
        var dispatched = 0
        var do_shuffle = (
            self.faults.has_fault(FAULT_SCHED_SHUFFLE)
            and self.faults.sched_shuffle_pct > 0
        )
        while dispatched < max_events:
            var best_idx = -1
            if do_shuffle and self.rng.chance_pct(
                self.faults.sched_shuffle_pct
            ):
                var due_seen: UInt64 = 0
                for i in range(len(self._pending)):
                    if self._pending[i].deliver_at_ns <= self.virtual_now_ns:
                        due_seen += 1
                        if due_seen == 1 or self.rng.next_bound(due_seen) == 0:
                            best_idx = i
            else:
                var best_time: UInt64 = 0
                var best_seq: UInt64 = 0
                for i in range(len(self._pending)):
                    var ev = self._pending[i].copy()
                    if ev.deliver_at_ns <= self.virtual_now_ns:
                        if (
                            best_idx < 0
                            or ev.deliver_at_ns < best_time
                            or (
                                ev.deliver_at_ns == best_time
                                and ev.seq < best_seq
                            )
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
                var b = Int(ev.bid) & self._buf_mask
                self.active_leases.unsafe_ptr().unsafe_offset(b)[] += 1
                self.allocated_slabs += 1
                if ev.inc_more:
                    self.mark_kernel_done(ev.bid)
            self.flight.record(
                self.virtual_now_ns, FLIGHT_DELIVER, -1, ev.res, ev.flags
            )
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


# ===-----------------------------------------------------------------------===#
# Multi-Shard Single-Threaded Deterministic `SimWorld` / `SimCluster` (`12.1`)
# ===-----------------------------------------------------------------------===#


struct _SimCrossNodePacket(Copyable, Movable):
    var src_node: Int
    var dst_node: Int
    var dst_fd: Int32
    var deliver_at_ns: UInt64
    var payload: List[UInt8]
    var is_dgram: Bool
    var src_port: UInt16
    var seq: UInt64

    def __init__(
        out self,
        src_node: Int,
        dst_node: Int,
        dst_fd: Int32,
        deliver_at_ns: UInt64,
        var payload: List[UInt8],
        is_dgram: Bool,
        src_port: UInt16,
        seq: UInt64,
    ):
        self.src_node = src_node
        self.dst_node = dst_node
        self.dst_fd = dst_fd
        self.deliver_at_ns = deliver_at_ns
        self.payload = payload^
        self.is_dgram = is_dgram
        self.src_port = src_port
        self.seq = seq


struct SimWorld(Deinitable, not Movable):
    """Single-threaded deterministic multi-shard/multi-node DST coordinator (`12.1`).

    Drives `N` independent `SimProactor` shards/nodes in lockstep on one OS
    thread with a shared virtual clock, seeded cross-node routing & partitions,
    and randomized shard step interleaving (`SimFaultConfig.sched_shuffle_pct`).
    """

    var seed: UInt64
    var rng: Xoshiro256StarStar
    var global_now_ns: UInt64
    var faults: SimFaultConfig
    var _nodes: List[MutPointer[SimProactor, MutUnsafeUntrackedOrigin]]
    var _node_partitions: List[Tuple[Int, Int]]
    var _in_flight: List[_SimCrossNodePacket]
    var _step_order: List[Int]
    var _next_pkt_seq: UInt64
    var total_steps: Int
    var cross_node_delivered: Int
    var cross_node_dropped: Int

    def __init__(
        out self,
        num_nodes: Int,
        seed: UInt64 = 0x9E3779B97F4A7C15,
        faults: SimFaultConfig = SimFaultConfig(),
    ):
        var count = num_nodes if num_nodes > 0 else 1
        self.seed = seed
        self.rng = Xoshiro256StarStar(seed)
        self.global_now_ns = 0
        self.faults = faults.copy()
        self._nodes = List[MutPointer[SimProactor, MutUnsafeUntrackedOrigin]](
            capacity=count
        )
        self._node_partitions = List[Tuple[Int, Int]]()
        self._in_flight = List[_SimCrossNodePacket]()
        self._step_order = List[Int](capacity=count)
        self._next_pkt_seq = 1
        self.total_steps = 0
        self.cross_node_delivered = 0
        self.cross_node_dropped = 0

        for i in range(count):
            var node_seed = self.rng.next_u64()
            var a = alloc(Layout[SimProactor](length=1))
            var p = a.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var node_faults = faults.copy()

            def _mk_sim() {imm node_seed, imm node_faults} -> SimProactor:
                return SimProactor(node_seed, node_faults)

            p.unsafe_write(init_with=_mk_sim)
            _ = a^.unsafe_leak()
            self._nodes.append(p)
            self._step_order.append(i)

    def __deinit__(deinit self):
        for i in range(len(self._nodes)):
            var p = self._nodes[i]
            p.unsafe_deinit_pointee()
            dealloc(
                Allocation(
                    unsafe_owned_ptr=p, layout=Layout[SimProactor](length=1)
                )
            )

    @inline(.always)
    def node_count(self) -> Int:
        return len(self._nodes)

    @inline(.always)
    def node_ptr(
        self, idx: Int
    ) -> MutPointer[SimProactor, MutUnsafeUntrackedOrigin]:
        return self._nodes[idx]

    def partition_nodes(mut self, a: Int, b: Int, bidirectional: Bool = True):
        """Partitions network link from node `a` -> node `b` (or bidirectionally).
        """
        if not self.is_node_partitioned(a, b):
            self._node_partitions.append((a, b))
        if bidirectional and not self.is_node_partitioned(b, a):
            self._node_partitions.append((b, a))

    def heal_nodes(mut self, a: Int, b: Int, bidirectional: Bool = True):
        var i = len(self._node_partitions) - 1
        while i >= 0:
            var p = self._node_partitions[i]
            if (p[0] == a and p[1] == b) or (
                bidirectional and p[0] == b and p[1] == a
            ):
                var last = len(self._node_partitions) - 1
                if i != last:
                    self._node_partitions[i] = self._node_partitions[last]
                _ = self._node_partitions.pop()
            i -= 1

    def heal_all_nodes(mut self):
        self._node_partitions.clear()

    def is_node_partitioned(self, src: Int, dst: Int) -> Bool:
        for i in range(len(self._node_partitions)):
            if (
                self._node_partitions[i][0] == src
                and self._node_partitions[i][1] == dst
            ):
                return True
        return False

    def _sample_link_delay(mut self) -> UInt64:
        var span = (
            self.faults.max_delay_ns
            - self.faults.min_delay_ns if self.faults.max_delay_ns
            > self.faults.min_delay_ns else UInt64(0)
        )
        var d = self.faults.min_delay_ns + (
            self.rng.next_bound(span + 1) if span > 0 else UInt64(0)
        )
        if (
            self.faults.has_fault(FAULT_TAIL_SPIKE)
            and self.faults.tail_spike_pct > 0
            and self.faults.tail_spike_max_ns > 0
            and self.rng.chance_pct(self.faults.tail_spike_pct)
        ):
            d += UInt64(1) + self.rng.next_bound(self.faults.tail_spike_max_ns)
        return d

    def send_cross_node(
        mut self,
        src_node: Int,
        dst_node: Int,
        dst_fd: Int32,
        data: Span[UInt8, _],
        is_dgram: Bool = False,
        src_port: UInt16 = 0,
    ) -> Bool:
        """Queues a cross-node stream/datagram payload subject to node partitions and seeded latency.
        """
        if (
            src_node < 0
            or src_node >= len(self._nodes)
            or dst_node < 0
            or dst_node >= len(self._nodes)
        ):
            return False
        if self.is_node_partitioned(src_node, dst_node):
            self.cross_node_dropped += 1
            return False
        var payload = List[UInt8](capacity=len(data))
        for i in range(len(data)):
            payload.append(data[i])
        var delay = self._sample_link_delay()
        var seq = self._next_pkt_seq
        self._next_pkt_seq += 1
        self._in_flight.append(
            _SimCrossNodePacket(
                src_node=src_node,
                dst_node=dst_node,
                dst_fd=dst_fd,
                deliver_at_ns=self.global_now_ns + delay,
                payload=payload^,
                is_dgram=is_dgram,
                src_port=src_port,
                seq=seq,
            )
        )
        return True

    def _deliver_due_cross_node(mut self) -> Int:
        var delivered = 0
        var i = 0
        while i < len(self._in_flight):
            if self._in_flight[i].deliver_at_ns <= self.global_now_ns:
                var pkt = self._in_flight[i].copy()
                var last = len(self._in_flight) - 1
                if i != last:
                    self._in_flight[i] = self._in_flight[last].copy()
                _ = self._in_flight.pop()
                if self.is_node_partitioned(pkt.src_node, pkt.dst_node):
                    self.cross_node_dropped += 1
                    continue
                var dst = self._nodes[pkt.dst_node]
                if pkt.is_dgram:
                    dst[].push_udp_datagram(
                        pkt.dst_fd, Span(pkt.payload), pkt.src_port
                    )
                else:
                    dst[].push_rx_bytes(
                        pkt.dst_fd,
                        pkt.payload.unsafe_ptr().unsafe_mut_cast[False](),
                        len(pkt.payload),
                    )
                self.cross_node_delivered += 1
                delivered += 1
            else:
                i += 1
        return delivered

    def _shuffle_step_order(mut self):
        var n = len(self._step_order)
        for i in range(n):
            self._step_order[i] = i
        if (
            n > 1
            and self.faults.has_fault(FAULT_SCHED_SHUFFLE)
            and self.rng.chance_pct(self.faults.sched_shuffle_pct)
        ):
            for i in range(n - 1, 0, -1):
                var j = Int(self.rng.next_bound(UInt64(i + 1)))
                var tmp = self._step_order[i]
                self._step_order[i] = self._step_order[j]
                self._step_order[j] = tmp

    def _earliest_event_ns(self) -> Optional[UInt64]:
        var found = False
        var best: UInt64 = 0
        for i in range(len(self._in_flight)):
            var t = self._in_flight[i].deliver_at_ns
            if not found or t < best:
                found = True
                best = t
        for i in range(len(self._nodes)):
            if case .some(t) = self._nodes[i][].earliest_pending_time():
                if not found or t < best:
                    found = True
                    best = t
        if found:
            return Optional(best)
        return None

    def step(mut self, mut worker: WorkerHandle, delta_ns: UInt64 = 0) -> Int:
        """Advances shared virtual clock by `delta_ns` and steps all nodes deterministically.
        """
        self.global_now_ns += delta_ns
        self.total_steps += 1
        var progressed = self._deliver_due_cross_node()
        self._shuffle_step_order()
        for k in range(len(self._step_order)):
            var idx = self._step_order[k]
            var node = self._nodes[idx]
            node[].virtual_now_ns = self.global_now_ns
            progressed += node[].harvest_completions(64, worker)
        return progressed

    def run_until_idle(
        mut self, mut worker: WorkerHandle, max_steps: Int = 10_000
    ) -> Int:
        """Jumps `global_now_ns` to each earliest event across all nodes until quiescent.
        """
        var total = 0
        for _ in range(max_steps):
            var n = self.step(worker, UInt64(0))
            if n > 0:
                total += n
                continue
            if case .some(next_t) = self._earliest_event_ns():
                if next_t > self.global_now_ns:
                    self.global_now_ns = next_t
                var m = self.step(worker, UInt64(0))
                total += m
                if m == 0 and len(self._in_flight) == 0:
                    break
            else:
                break
        return total

    def verify_all_invariants(self, strict_fds: Bool = True) -> Bool:
        if len(self._in_flight) != 0:
            return False
        for i in range(len(self._nodes)):
            if not self._nodes[i][].verify_invariants(strict_fds):
                return False
        return True

    def assert_all_invariants(self, strict_fds: Bool = True) raises:
        if len(self._in_flight) != 0:
            raise Error(
                String(
                    t"SimWorld stranded cross-node packets (seed={self.seed}):"
                    t" in_flight={len(self._in_flight)}"
                )
            )
        for i in range(len(self._nodes)):
            self._nodes[i][].assert_invariants(strict_fds)


comptime SimCluster = SimWorld
