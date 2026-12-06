"""Phase 6 Honest Self-Contained Macrobenchmark Suite (`pixi run bench-macro`).

Implements 100% self-contained Mojo/POSIX workloads (see `DESIGN.md` &
`PERFORMANCE_IMPACT.md`) with fixed-allocation `HdrHistogram` (`p50`/`p99`/`p99.9`/`p99.99`), QPS,
RSS (`getrusage`), `alloc_spy`, and syscall / context-switch counters, emitting a
human-readable table plus structured CSV and JSON blocks:
  1. TCP Echo (64B / 1KB / 64KB, matched concurrent connections across all 3):
     Layer-0 `KqueueProactor` (`IntrusiveOpQueue`) vs Layer-1 `FiberIo`
     (`BL-12` stack-top CB + single `poll_and_wait`, `0` allocs) vs Concurrent
     POSIX Blocking Baseline (`conns` server + `conns` client threads)
  2. HTTP/1.1 Pipelined Plaintext Server (`P=16`, 2-thread separate server &
     client proactors for `32c` & `1c`, reporting true full-batch `batch_p50`/
     `batch_p99`/`batch_p99.9` distinctly from amortized per-request latency)
  3. 90/10 Skewed Hot-Core Stress (`Runtime` 4 shards):
     Strict `!Send` TPC vs Idle `Send` Stealing (`p99` tail comparison)
  4. Fine-Grained Heartbeat Tree-Sum (16.7M) & Parallel Quicksort (262K):
     Sequential vs `Heartbeat` `ComputeCtx` (128B lock-free Chase-Lev deque +
     `join_recurse` + `split_disjoint_mut`) vs POSIX `pthread` Pool Baseline
     (each run sequentially with zero cross-pool spinner contention)
"""

from std.atomic import Atomic, Ordering
from std.collections import Array, List
from std.ffi import OwnedDLHandle, c_int, c_uint, external_call
from std.memory import (
    Allocation,
    ImmPointer,
    Layout,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
)
from std.sys import CompilationTarget, inlined_assembly, size_of
from std.time import sleep

from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    IntrusiveOpQueue,
    OpKind,
    OpStateCode,
    TimerNode,
    WorkerHandle,
)
from perno.fiber.executor import FiberExecutor, FiberIo
from perno.fiber.stack_pool import VirtualStack
from perno.io.tcp import TcpStream
from perno.mem.clock import CalibratedClock
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.sim import SimProactor, Xoshiro256StarStar
from perno.proactor.traits import Proactor, ProactorConfig
from perno.sched.heartbeat import (
    ComputeCtx,
    ComputeWorkerSlot,
    split_disjoint_mut,
    verify_heartbeat_abi,
)
from perno.sched.runtime import Runtime, RuntimeConfig
from perno.sys.arch import clz64, cpu_relax
from perno.sys.posix import RUSAGE_SELF, getrusage, rusage_t
from perno.sys.socket import (
    AF_INET,
    SOCK_STREAM,
    bind as sys_bind,
    close as sys_close,
    connect as sys_connect,
    getsockname,
    listen as sys_listen,
    make_sockaddr_in_ipv4,
    recv as sys_recv,
    send as sys_send,
    set_nonblocking,
    set_nosigpipe,
    set_reuseaddr,
    set_tcp_nodelay,
    sockaddr_in,
    sockaddr_in_port,
    socket as sys_socket,
)
from perno.sys.thread import (
    QOS_CLASS_USER_INITIATED,
    QOS_CLASS_USER_INTERACTIVE,
    Thread,
    detect_p_core_count,
    set_current_thread_affinity,
    set_current_thread_qos,
)


# ===-----------------------------------------------------------------------===#
# Fixed-Allocation HdrHistogram (Zero Heap Allocations on `record`)
# ===-----------------------------------------------------------------------===#


comptime HDR_SUB_BITS: Int = 4
comptime HDR_SUB_BUCKETS: Int = 16  # 1 << 4
comptime HDR_EXPONENTS: Int = 60
comptime HDR_TOTAL_BUCKETS: Int = HDR_EXPONENTS * HDR_SUB_BUCKETS  # 960 buckets


struct HdrHistogram(Movable):
    """Fixed-size log-linear latency histogram (`~6.25%` precision, zero allocs on record).
    """

    var _buckets: Array[UInt64, HDR_TOTAL_BUCKETS]
    var _count: UInt64
    var _sum_ns: UInt128
    var _min_ns: UInt64
    var _max_ns: UInt64

    def __init__(out self):
        self._buckets = Array[UInt64, HDR_TOTAL_BUCKETS](fill=UInt64(0))
        self._count = 0
        self._sum_ns = 0
        self._min_ns = UInt64.max
        self._max_ns = 0

    def reset(mut self):
        for i in range(HDR_TOTAL_BUCKETS):
            self._buckets[i] = 0
        self._count = 0
        self._sum_ns = 0
        self._min_ns = UInt64.max
        self._max_ns = 0

    @inline(.always)
    @staticmethod
    def _bucket_index(val: UInt64) -> Int:
        if val < UInt64(HDR_SUB_BUCKETS):
            return Int(val)
        var msb = 63 - clz64(val)
        var shift = msb - HDR_SUB_BITS
        var sub = Int((val >> UInt64(shift)) & UInt64(HDR_SUB_BUCKETS - 1))
        var idx = (msb - HDR_SUB_BITS + 1) * HDR_SUB_BUCKETS + sub
        if idx >= HDR_TOTAL_BUCKETS:
            return HDR_TOTAL_BUCKETS - 1
        return idx

    @staticmethod
    def _bucket_value(idx: Int) -> UInt64:
        if idx < HDR_SUB_BUCKETS:
            return UInt64(idx)
        var group = idx // HDR_SUB_BUCKETS
        var sub = idx % HDR_SUB_BUCKETS
        var msb = group + HDR_SUB_BITS - 1
        var shift = msb - HDR_SUB_BITS
        return UInt64(HDR_SUB_BUCKETS + sub) << UInt64(shift)

    @inline(.always)
    def record(mut self, value_ns: UInt64):
        var idx = Self._bucket_index(value_ns)
        self._buckets[idx] += 1
        self._count += 1
        self._sum_ns += UInt128(value_ns)
        if value_ns < self._min_ns:
            self._min_ns = value_ns
        if value_ns > self._max_ns:
            self._max_ns = value_ns

    def merge_from(mut self, ref other: HdrHistogram):
        for i in range(HDR_TOTAL_BUCKETS):
            self._buckets[i] += other._buckets[i]
        self._count += other._count
        self._sum_ns += other._sum_ns
        if other._min_ns < self._min_ns:
            self._min_ns = other._min_ns
        if other._max_ns > self._max_ns:
            self._max_ns = other._max_ns

    def count(self) -> UInt64:
        return self._count

    def mean_ns(self) -> Float64:
        if self._count == 0:
            return 0.0
        return Float64(self._sum_ns) / Float64(self._count)

    def percentile_ns(self, pct: Float64) -> UInt64:
        if self._count == 0:
            return 0
        var target = UInt64(Float64(self._count) * (pct / 100.0))
        if target == 0:
            target = 1
        var seen: UInt64 = 0
        for i in range(HDR_TOTAL_BUCKETS):
            seen += self._buckets[i]
            if seen >= target:
                var v = Self._bucket_value(i)
                if v > self._max_ns:
                    return self._max_ns
                if v < self._min_ns:
                    return self._min_ns
                return v
        return self._max_ns


# ===-----------------------------------------------------------------------===#
# Alloc Spy, RSS / Syscall Telemetry, & Report Record
# ===-----------------------------------------------------------------------===#


struct _AllocSpy(Movable):
    var active: Bool
    var _dl: Optional[OwnedDLHandle]

    def __init__(out self):
        var ok = False
        var handle = Optional[OwnedDLHandle](None)
        try:
            var dl = OwnedDLHandle()
            if dl.check_symbol("perno_alloc_spy_count") and dl.check_symbol(
                "perno_alloc_spy_reset"
            ):
                ok = True
                handle = Optional(dl^)
        except:
            ok = False
        self.active = ok
        self._dl = handle^
        if self.active:
            self.reset()
            _ = self.count()

    def reset(self):
        if not self.active:
            return
        if case .some(ref dl) = self._dl:
            try:
                var fn_reset = dl.get_function[NoneType](
                    "perno_alloc_spy_reset"
                )
                fn_reset()
            except:
                pass

    def count(self) -> UInt64:
        if not self.active:
            return 0
        if case .some(ref dl) = self._dl:
            try:
                var fn_count = dl.get_function[UInt64]("perno_alloc_spy_count")
                return fn_count()
            except:
                return 0
        return 0


@align(128)
struct _PaddedAtomicInt(Defaultable, not Movable):
    var val: Atomic[Int]

    def __init__(out self):
        self.val = Atomic[Int](0)


@align(128)
struct _PaddedAtomicU8(Defaultable, not Movable):
    var val: Atomic[UInt8]

    def __init__(out self):
        self.val = Atomic[UInt8](0)


def _current_rss_kb() -> Int64:
    var ru = rusage_t()
    if getrusage(RUSAGE_SELF, Pointer(to=ru)) != 0:
        return 0
    comptime if CompilationTarget.is_macos():
        return ru.ru_maxrss // 1024
    else:
        return ru.ru_maxrss


def _current_ctx_switches() -> Tuple[Int64, Int64]:
    var ru = rusage_t()
    if getrusage(RUSAGE_SELF, Pointer(to=ru)) != 0:
        return (0, 0)
    return (ru.ru_nvcsw, ru.ru_nivcsw)


@fieldwise_init
struct BenchResult(Copyable, Movable):
    var suite: String
    var variant: String
    var qps: Float64
    var p50_us: Float64
    var p99_us: Float64
    var p999_us: Float64
    var p9999_us: Float64
    var wall_ms: Float64
    var rss_kb: Int64
    var syscalls: Int
    var write_arms: Int
    var allocs: UInt64
    var extra: String


def _make_result(
    suite: String,
    variant: String,
    ops: Int,
    wall_ns: UInt64,
    ref hist: HdrHistogram,
    syscalls: Int = 0,
    write_arms: Int = 0,
    allocs: UInt64 = 0,
    extra: String = "",
) -> BenchResult:
    var qps = (
        Float64(ops) * 1_000_000_000.0 / Float64(wall_ns) if wall_ns
        > 0 else 0.0
    )
    return BenchResult(
        suite=suite,
        variant=variant,
        qps=qps,
        p50_us=Float64(hist.percentile_ns(50.0)) / 1000.0,
        p99_us=Float64(hist.percentile_ns(99.0)) / 1000.0,
        p999_us=Float64(hist.percentile_ns(99.9)) / 1000.0,
        p9999_us=Float64(hist.percentile_ns(99.99)) / 1000.0,
        wall_ms=Float64(wall_ns) / 1_000_000.0,
        rss_kb=_current_rss_kb(),
        syscalls=syscalls,
        write_arms=write_arms,
        allocs=allocs,
        extra=extra,
    )


# ===-----------------------------------------------------------------------===#
# Workload 1: TCP Echo (64B / 1KB / 64KB, Concurrent Connections)
#   - Layer-0 ProactorIo[KqueueProactor] / KqueueProactor async reactor
#   - Layer-1 FiberIo[KqueueProactor]
#   - POSIX Blocking Baseline (threaded blocking sockets)
# ===-----------------------------------------------------------------------===#


def _fill_pattern(
    ptr: MutPointer[UInt8, MutUntrackedOrigin], length: Int, seed_byte: UInt8
):
    for i in range(length):
        ptr[unsafe_offset=i] = UInt8((Int(seed_byte) + i) & 0xFF)


def _create_tcp_listener_raw(
    backlog: Int32 = 512,
) raises -> Tuple[Int32, UInt16]:
    var lfd = Int32(sys_socket(AF_INET, SOCK_STREAM, 0))
    if lfd < 0:
        raise Error("socket(listen) failed")
    _ = set_reuseaddr(lfd, True)
    _ = set_nosigpipe(lfd, True)
    var sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), UInt16(0))
    if (
        sys_bind(
            lfd,
            Pointer(to=sa).unsafe_bitcast[NoneType](),
            c_uint(size_of[sockaddr_in]()),
        )
        != 0
    ):
        _ = sys_close(lfd)
        raise Error("bind failed")
    _ = sa
    if sys_listen(lfd, c_int(backlog)) != 0:
        _ = sys_close(lfd)
        raise Error("listen failed")
    var bound = sockaddr_in()
    var blen = c_uint(size_of[sockaddr_in]())
    if (
        getsockname(
            lfd,
            Pointer(to=bound).unsafe_bitcast[NoneType](),
            Pointer(to=blen),
        )
        != 0
    ):
        _ = sys_close(lfd)
        raise Error("getsockname failed")
    return (lfd, sockaddr_in_port(bound))


def _connect_blocking_pair(
    port: UInt16, lfd: Int32
) raises -> Tuple[Int32, Int32]:
    var cfd = Int32(sys_socket(AF_INET, SOCK_STREAM, 0))
    if cfd < 0:
        raise Error("socket(client) failed")
    _ = set_nosigpipe(cfd, True)
    _ = set_tcp_nodelay(cfd, True)
    var peer = make_sockaddr_in_ipv4(UInt32(0x7F000001), port)
    if (
        sys_connect(
            cfd,
            Pointer(to=peer).unsafe_bitcast[NoneType](),
            c_uint(size_of[sockaddr_in]()),
        )
        != 0
    ):
        _ = sys_close(cfd)
        raise Error("connect failed")
    _ = peer
    var null_addr = Optional[MutOpaquePointer[MutUntrackedOrigin]]()
    var null_len = Optional[MutPointer[c_uint, MutUntrackedOrigin]]()
    var sfd = Int32(
        external_call["accept", c_int](c_int(lfd), null_addr, null_len)
    )
    if sfd < 0:
        _ = sys_close(cfd)
        raise Error("accept failed")
    _ = set_nosigpipe(sfd, True)
    _ = set_tcp_nodelay(sfd, True)
    return (sfd, cfd)


struct _PosixEchoConnArgs(Copyable, Movable):
    var sfd: Int32
    var payload_bytes: Int

    def __init__(out self, sfd: Int32, payload_bytes: Int):
        self.sfd = sfd
        self.payload_bytes = payload_bytes


def _posix_blocking_echo_worker(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_PosixEchoConnArgs]()
    var sfd = a[].sfd
    var plen = a[].payload_bytes
    var buf_alloc = alloc(Layout[UInt8](length=plen))
    var buf_ptr = buf_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    while True:
        var got = 0
        var eof = False
        while got < plen:
            var n = sys_recv(
                c_int(sfd),
                buf_ptr.unsafe_offset(got).unsafe_bitcast[NoneType](),
                plen - got,
                c_int(0),
            )
            if n <= 0:
                eof = True
                break
            got += n
        if eof:
            break
        var sent = 0
        while sent < plen:
            var m = sys_send(
                c_int(sfd),
                buf_ptr.unsafe_offset(sent)
                .unsafe_mut_cast[False]()
                .unsafe_bitcast[NoneType](),
                plen - sent,
                c_int(0),
            )
            if m <= 0:
                eof = True
                break
            sent += m
        if eof:
            break
    dealloc(buf_alloc^)
    _ = sys_close(sfd)
    return arg


def _blocking_send_all(
    fd: Int32, ptr: MutPointer[UInt8, MutUntrackedOrigin], n: Int
) raises:
    var sent = 0
    while sent < n:
        var m = sys_send(
            c_int(fd),
            ptr.unsafe_offset(sent)
            .unsafe_mut_cast[False]()
            .unsafe_bitcast[NoneType](),
            n - sent,
            c_int(0),
        )
        if m <= 0:
            raise Error("blocking send failed")
        sent += m


def _blocking_recv_all(
    fd: Int32, ptr: MutPointer[UInt8, MutUntrackedOrigin], n: Int
) raises:
    var got = 0
    while got < n:
        var m = sys_recv(
            c_int(fd),
            ptr.unsafe_offset(got).unsafe_bitcast[NoneType](),
            n - got,
            c_int(0),
        )
        if m <= 0:
            raise Error("blocking recv failed")
        got += m


@fieldwise_init
struct _PosixEchoClientArgs(Copyable, Movable):
    var cfd: Int32
    var payload_bytes: Int
    var rounds: Int
    var tx_ptr: MutPointer[UInt8, MutUntrackedOrigin]
    var clock: CalibratedClock
    var ready_cnt: MutPointer[Atomic[Int], MutUntrackedOrigin]
    var go_flag: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var hist_ptr: MutPointer[HdrHistogram, MutUntrackedOrigin]
    var failed: MutPointer[Atomic[UInt8], MutUntrackedOrigin]


def _posix_blocking_client_worker(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_PosixEchoClientArgs]()
    var cfd = a[].cfd
    var plen = a[].payload_bytes
    var rounds = a[].rounds
    var tx_ptr = a[].tx_ptr
    var clock = a[].clock
    var rx_alloc = alloc(Layout[UInt8](length=plen))
    var rx_ptr = rx_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    try:
        # 1-round warmup before barrier
        _blocking_send_all(cfd, tx_ptr, plen)
        _blocking_recv_all(cfd, rx_ptr, plen)
        _ = a[].ready_cnt[].fetch_add[ordering=Ordering.release](1)
        while a[].go_flag[].load[ordering=Ordering.acquire]() == UInt8(0):
            cpu_relax()
        for _ in range(rounds):
            var t0 = clock.now_raw()
            _blocking_send_all(cfd, tx_ptr, plen)
            _blocking_recv_all(cfd, rx_ptr, plen)
            var t1 = clock.now_raw()
            a[].hist_ptr[].record(clock.elapsed_ns(t0, t1))
    except:
        a[].failed[].store[ordering=Ordering.release](UInt8(1))
        _ = a[].ready_cnt[].fetch_add[ordering=Ordering.release](1)
    finally:
        dealloc(rx_alloc^)
    return arg


def _bench_tcp_echo_posix(
    payload_bytes: Int,
    conns: Int,
    rounds_per_conn: Int,
    clock: CalibratedClock,
) raises -> BenchResult:
    """Honest concurrent POSIX blocking baseline: `conns` server threads + `conns` concurrent client threads.
    """
    var lp = _create_tcp_listener_raw(Int32(conns + 16))
    var lfd = lp[0]
    var port = lp[1]

    var cfds = List[Int32](capacity=conns)
    var s_args = List[_PosixEchoConnArgs](capacity=conns)
    var s_threads = List[Thread](capacity=conns)
    var c_args = List[_PosixEchoClientArgs](capacity=conns)
    var c_threads = List[Thread](capacity=conns)

    var tx_alloc = alloc(Layout[UInt8](length=payload_bytes))
    var tx_ptr = tx_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    _fill_pattern(tx_ptr, payload_bytes, UInt8(0x5A))

    var hists_alloc = alloc(Layout[HdrHistogram](length=conns))
    var hists = hists_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    for i in range(conns):
        hists.unsafe_offset(i).unsafe_write(HdrHistogram())

    var ready_cnt = _PaddedAtomicInt()
    var go_flag = _PaddedAtomicU8()
    var failed = _PaddedAtomicU8()
    var ready_ptr = Pointer(to=ready_cnt.val).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var go_ptr = Pointer(to=go_flag.val).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var fail_ptr = Pointer(to=failed.val).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    var hist = HdrHistogram()
    var t0_all: UInt64
    var t1_all: UInt64
    try:
        for i in range(conns):
            var pair = _connect_blocking_pair(port, lfd)
            s_args.append(_PosixEchoConnArgs(pair[0], payload_bytes))
            cfds.append(pair[1])
            c_args.append(
                _PosixEchoClientArgs(
                    pair[1],
                    payload_bytes,
                    rounds_per_conn,
                    tx_ptr,
                    clock,
                    ready_ptr,
                    go_ptr,
                    hists.unsafe_offset(i),
                    fail_ptr,
                )
            )

        for i in range(conns):
            s_threads.append(
                Thread.spawn(
                    _posix_blocking_echo_worker,
                    Pointer(to=s_args[i])
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin](),
                )
            )
        for i in range(conns):
            c_threads.append(
                Thread.spawn(
                    _posix_blocking_client_worker,
                    Pointer(to=c_args[i])
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin](),
                )
            )

        while ready_cnt.val.load[ordering=Ordering.acquire]() < conns:
            cpu_relax()

        t0_all = clock.now_raw()
        go_flag.val.store[ordering=Ordering.release](UInt8(1))
        for i in range(len(c_threads)):
            _ = c_threads[i].join()
        t1_all = clock.now_raw()

        if failed.val.load[ordering=Ordering.acquire]() != UInt8(0):
            raise Error("POSIX concurrent blocking client failed")

        for i in range(conns):
            hist.merge_from(hists[unsafe_offset=i])
    finally:
        go_flag.val.store[ordering=Ordering.release](UInt8(1))
        for i in range(len(cfds)):
            _ = sys_close(cfds[i])
        for i in range(len(s_threads)):
            _ = s_threads[i].join()
        _ = s_args^
        _ = c_args^
        _ = ready_cnt
        _ = go_flag
        _ = failed
        _ = sys_close(lfd)
        for i in range(conns):
            hists.unsafe_offset(i).unsafe_deinit_pointee()
        dealloc(hists_alloc^)
        dealloc(tx_alloc^)

    return _make_result(
        String(t"TCP Echo {payload_bytes}B ({conns}c)"),
        "POSIX Blocking (conc)",
        conns * rounds_per_conn,
        clock.elapsed_ns(t0_all, t1_all),
        hist,
        extra=String(t"conns={conns};threads={conns * 2}"),
    )


struct _L0EchoSlot(not Movable):
    var srv_hdr: IntrusiveOpHeader
    var cli_hdr: IntrusiveOpHeader
    var sfd: Int32
    var cfd: Int32
    var phase: UInt8  # 0=cli_send, 1=cli_recv, 2=done
    var srv_phase: UInt8  # 0=srv_recv, 1=srv_send
    var s_off: Int
    var c_off: Int
    var plen: Int
    var srv_buf: MutPointer[UInt8, MutUntrackedOrigin]
    var cli_tx: MutPointer[UInt8, MutUntrackedOrigin]
    var cli_rx: MutPointer[UInt8, MutUntrackedOrigin]
    var t0_raw: UInt64
    var rounds_left: Int
    var hist: MutPointer[HdrHistogram, MutUntrackedOrigin]
    var clock: CalibratedClock
    var proactor: MutPointer[KqueueProactor, MutUntrackedOrigin]
    var active_done: MutPointer[Int, MutUntrackedOrigin]

    def __init__(
        out self,
        sfd: Int32,
        cfd: Int32,
        plen: Int,
        srv_buf: MutPointer[UInt8, MutUntrackedOrigin],
        cli_tx: MutPointer[UInt8, MutUntrackedOrigin],
        cli_rx: MutPointer[UInt8, MutUntrackedOrigin],
        rounds: Int,
        hist: MutPointer[HdrHistogram, MutUntrackedOrigin],
        clock: CalibratedClock,
        proactor: MutPointer[KqueueProactor, MutUntrackedOrigin],
        active_done: MutPointer[Int, MutUntrackedOrigin],
    ):
        self.srv_hdr = IntrusiveOpHeader(OpKind.RECV, _l0_srv_echo_cb)
        self.cli_hdr = IntrusiveOpHeader(OpKind.SEND, _l0_cli_echo_cb)
        self.sfd = sfd
        self.cfd = cfd
        self.phase = 0
        self.srv_phase = 0
        self.s_off = 0
        self.c_off = 0
        self.plen = plen
        self.srv_buf = srv_buf
        self.cli_tx = cli_tx
        self.cli_rx = cli_rx
        self.t0_raw = 0
        self.rounds_left = rounds
        self.hist = hist
        self.clock = clock
        self.proactor = proactor
        self.active_done = active_done


def _l0_srv_echo_cb(
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var slot = op.unsafe_bitcast[_L0EchoSlot]()
    if res <= 0:
        return
    if slot[].srv_phase == 0:
        slot[].s_off += Int(res)
        if slot[].s_off < slot[].plen:
            slot[].proactor[].submit_recv(
                op,
                slot[].sfd,
                slot[].srv_buf.unsafe_offset(slot[].s_off),
                slot[].plen - slot[].s_off,
                worker,
            )
            return
        slot[].srv_phase = 1
        slot[].s_off = 0
        slot[].proactor[].submit_send(
            op,
            slot[].sfd,
            slot[].srv_buf.unsafe_mut_cast[False](),
            slot[].plen,
            worker,
        )
    else:
        slot[].s_off += Int(res)
        if slot[].s_off < slot[].plen:
            slot[].proactor[].submit_send(
                op,
                slot[].sfd,
                slot[]
                .srv_buf.unsafe_offset(slot[].s_off)
                .unsafe_mut_cast[False](),
                slot[].plen - slot[].s_off,
                worker,
            )
            return
        slot[].srv_phase = 0
        slot[].s_off = 0
        slot[].proactor[].submit_recv(
            op, slot[].sfd, slot[].srv_buf, slot[].plen, worker
        )


def _l0_cli_echo_cb(
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var slot = MutPointer[_L0EchoSlot, MutUntrackedOrigin](
        unsafe_from_address=Int(op) - size_of[IntrusiveOpHeader]()
    )
    if res <= 0:
        slot[].phase = 2
        slot[].active_done[] += 1
        return
    if slot[].phase == 0:
        slot[].c_off += Int(res)
        if slot[].c_off < slot[].plen:
            slot[].proactor[].submit_send(
                op,
                slot[].cfd,
                slot[]
                .cli_tx.unsafe_offset(slot[].c_off)
                .unsafe_mut_cast[False](),
                slot[].plen - slot[].c_off,
                worker,
            )
            return
        slot[].phase = 1
        slot[].c_off = 0
        slot[].proactor[].submit_recv(
            op, slot[].cfd, slot[].cli_rx, slot[].plen, worker
        )
    else:
        slot[].c_off += Int(res)
        if slot[].c_off < slot[].plen:
            slot[].proactor[].submit_recv(
                op,
                slot[].cfd,
                slot[].cli_rx.unsafe_offset(slot[].c_off),
                slot[].plen - slot[].c_off,
                worker,
            )
            return
        var t1 = slot[].clock.now_raw()
        slot[].hist[].record(slot[].clock.elapsed_ns(slot[].t0_raw, t1))
        slot[].rounds_left -= 1
        if slot[].rounds_left <= 0:
            slot[].phase = 2
            slot[].active_done[] += 1
            return
        slot[].phase = 0
        slot[].c_off = 0
        slot[].t0_raw = slot[].clock.now_raw()
        slot[].proactor[].submit_send(
            op,
            slot[].cfd,
            slot[].cli_tx.unsafe_mut_cast[False](),
            slot[].plen,
            worker,
        )


struct _MacroL0Loop(not Movable):
    var lifo: Optional[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]]
    var fifo: IntrusiveOpQueue
    var now_ns: UInt64

    def __init__(out self):
        self.lifo = None
        self.fifo = IntrusiveOpQueue()
        self.now_ns = 0


def _macro_push_lifo(
    s: MutOpaquePointer[MutUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
):
    var env = s.unsafe_bitcast[_MacroL0Loop]()
    if case .some(prev) = env[].lifo:
        env[].fifo.push_back(prev)
    env[].lifo = op


def _macro_push_fifo(
    s: MutOpaquePointer[MutUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
):
    var env = s.unsafe_bitcast[_MacroL0Loop]()
    env[].fifo.push_back(op)


def _macro_noop_timer_s(
    s: MutOpaquePointer[MutUntrackedOrigin],
    n: MutPointer[TimerNode, MutUntrackedOrigin],
    d: UInt64,
):
    pass


def _macro_noop_timer_c(
    s: MutOpaquePointer[MutUntrackedOrigin],
    n: MutPointer[TimerNode, MutUntrackedOrigin],
):
    pass


def _drain_macro_loop(mut env: _MacroL0Loop, mut wh: WorkerHandle):
    while True:
        var lo = env.lifo
        if case .some(op) = lo:
            env.lifo = None
            wh.inline_depth = 0
            op[].complete(wh, op[].res, op[].flags)
            continue
        if case .some(op) = env.fifo.pop_front():
            wh.inline_depth = 0
            op[].complete(wh, op[].res, op[].flags)
            continue
        break


def _bench_tcp_echo_l0(
    payload_bytes: Int,
    conns: Int,
    rounds_per_conn: Int,
    clock: CalibratedClock,
    spy: _AllocSpy,
) raises -> BenchResult:
    var lp = _create_tcp_listener_raw(Int32(conns + 16))
    var lfd = lp[0]
    var port = lp[1]

    var proactor = KqueueProactor(ProactorConfig())
    var env = _MacroL0Loop()
    var wh = WorkerHandle(
        shard_ptr=Pointer(to=env)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        now_ns_ptr=Pointer(to=env.now_ns)
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        shard_id=0,
        inline_depth=0,
        in_block_on=False,
        push_lifo_fn=_macro_push_lifo,
        push_fifo_fn=_macro_push_fifo,
        schedule_timer_fn=_macro_noop_timer_s,
        cancel_timer_fn=_macro_noop_timer_c,
    )

    var p_ptr = Pointer(to=proactor).unsafe_origin_cast[MutUntrackedOrigin]()
    var hist = HdrHistogram()
    var h_ptr = Pointer(to=hist).unsafe_origin_cast[MutUntrackedOrigin]()
    var done_conns = 0
    var done_ptr = Pointer(to=done_conns).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    var srv_bufs = alloc(Layout[UInt8](length=conns * payload_bytes))
    var tx_alloc = alloc(Layout[UInt8](length=payload_bytes))
    var rx_bufs = alloc(Layout[UInt8](length=conns * payload_bytes))
    var tx_ptr = tx_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    _fill_pattern(tx_ptr, payload_bytes, UInt8(0x3C))

    var slots_alloc = alloc(Layout[_L0EchoSlot](length=conns))
    var slots = slots_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var t0_all: UInt64
    var t1_all: UInt64
    var allocs: UInt64
    var syscalls: Int
    var write_arms: Int

    try:
        for i in range(conns):
            var pair = _connect_blocking_pair(port, lfd)
            _ = set_nonblocking(pair[0])
            _ = set_nonblocking(pair[1])
            var sb = (
                srv_bufs.unsafe_ptr()
                .unsafe_offset(i * payload_bytes)
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            var rb = (
                rx_bufs.unsafe_ptr()
                .unsafe_offset(i * payload_bytes)
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            var sfd_v = pair[0]
            var cfd_v = pair[1]

            def _mk_slot() {
                imm sfd_v,
                imm cfd_v,
                imm payload_bytes,
                imm sb,
                imm tx_ptr,
                imm rb,
                imm h_ptr,
                imm clock,
                imm p_ptr,
                imm done_ptr,
            } -> _L0EchoSlot:
                return _L0EchoSlot(
                    sfd_v,
                    cfd_v,
                    payload_bytes,
                    sb,
                    tx_ptr,
                    rb,
                    1,
                    h_ptr,
                    clock,
                    p_ptr,
                    done_ptr,
                )

            slots.unsafe_offset(i).unsafe_write(init_with=_mk_slot)
            _ = proactor.adapter.fd_table.ensure_slot(sfd_v, is_listener=False)
            _ = proactor.adapter.fd_table.ensure_slot(cfd_v, is_listener=False)

        # Warmup 1 round across all conns to prime EVFILT_READ
        for i in range(conns):
            var sp = slots.unsafe_offset(i)
            proactor.submit_recv(
                Pointer(to=sp[].srv_hdr).unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
                sp[].sfd,
                sp[].srv_buf,
                sp[].plen,
                wh,
            )
            sp[].t0_raw = clock.now_raw()
            proactor.submit_send(
                Pointer(to=sp[].cli_hdr).unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
                sp[].cfd,
                sp[].cli_tx.unsafe_mut_cast[False](),
                sp[].plen,
                wh,
            )
        while done_conns < conns:
            _drain_macro_loop(env, wh)
            if done_conns >= conns:
                break
            _ = proactor.poll_and_wait(Optional(UInt64(1_000_000)), wh)
            _drain_macro_loop(env, wh)

        # Reset for measured run
        hist.reset()
        done_conns = 0
        var sc_before = proactor.kqueue_syscalls
        var wa_before = proactor.kqueue_write_arm_count
        spy.reset()

        t0_all = clock.now_raw()
        for i in range(conns):
            var sp = slots.unsafe_offset(i)
            sp[].rounds_left = rounds_per_conn
            sp[].phase = 0
            sp[].c_off = 0
            sp[].t0_raw = clock.now_raw()
            proactor.submit_send(
                Pointer(to=sp[].cli_hdr).unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
                sp[].cfd,
                sp[].cli_tx.unsafe_mut_cast[False](),
                sp[].plen,
                wh,
            )
        while done_conns < conns:
            _drain_macro_loop(env, wh)
            if done_conns >= conns:
                break
            _ = proactor.poll_and_wait(Optional(UInt64(1_000_000)), wh)
            _drain_macro_loop(env, wh)
        t1_all = clock.now_raw()

        allocs = spy.count()
        syscalls = proactor.kqueue_syscalls - sc_before
        write_arms = proactor.kqueue_write_arm_count - wa_before

        for i in range(conns):
            var sp = slots.unsafe_offset(i)
            _ = sys_close(sp[].sfd)
            _ = sys_close(sp[].cfd)
    finally:
        _ = sys_close(lfd)
        dealloc(slots_alloc^)
        dealloc(srv_bufs^)
        dealloc(tx_alloc^)
        dealloc(rx_bufs^)

    return _make_result(
        String(t"TCP Echo {payload_bytes}B ({conns}c)"),
        "Layer-0 Kqueue",
        conns * rounds_per_conn,
        clock.elapsed_ns(t0_all, t1_all),
        hist,
        syscalls=syscalls,
        write_arms=write_arms,
        allocs=allocs,
        extra=String(t"conns={conns}"),
    )


@fieldwise_init
struct _FiberEchoConnState(Copyable, Movable):
    var sfd: Int32
    var cfd: Int32
    var plen: Int
    var rounds: Int
    var srv_buf: MutPointer[UInt8, MutUntrackedOrigin]
    var cli_tx: MutPointer[UInt8, MutUntrackedOrigin]
    var cli_rx: MutPointer[UInt8, MutUntrackedOrigin]
    var hist: MutPointer[HdrHistogram, MutUntrackedOrigin]
    var clock: CalibratedClock
    var done_count: MutPointer[Atomic[Int], MutUntrackedOrigin]
    var stop_flag: MutPointer[Atomic[UInt8], MutUntrackedOrigin]


def _fiber_srv_echo_fn(
    mut io: FiberIo[KqueueProactor],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var st = arg.unsafe_bitcast[_FiberEchoConnState]()
    var stream = TcpStream[Int32](st[].sfd)
    var plen = st[].plen
    var buf = st[].srv_buf
    var rounds = st[].rounds
    for _ in range(rounds):
        var got = 0
        var eof = False
        while got < plen:
            try:
                var n = stream.recv(io, buf.unsafe_offset(got), plen - got)
                if n <= 0:
                    eof = True
                    break
                got += n
            except:
                eof = True
                break
        if eof:
            break
        try:
            _ = stream.send_all(io, buf.unsafe_mut_cast[False](), plen)
        except:
            break


def _fiber_srv_entry(
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var io_ptr = io_opaque.unsafe_bitcast[FiberIo[KqueueProactor]]()
    _fiber_srv_echo_fn(io_ptr[], arg)


def _fiber_cli_echo_fn(
    mut io: FiberIo[KqueueProactor],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var st = arg.unsafe_bitcast[_FiberEchoConnState]()
    var stream = TcpStream[Int32](st[].cfd)
    var plen = st[].plen
    var tx = st[].cli_tx.unsafe_mut_cast[False]()
    var rx = st[].cli_rx
    var rounds = st[].rounds
    for _ in range(rounds):
        var t0 = st[].clock.now_raw()
        try:
            _ = stream.send_all(io, tx, plen)
            var got = 0
            while got < plen:
                var n = stream.recv(io, rx.unsafe_offset(got), plen - got)
                if n <= 0:
                    break
                got += n
        except:
            break
        var t1 = st[].clock.now_raw()
        st[].hist[].record(st[].clock.elapsed_ns(t0, t1))
    _ = st[].done_count[].fetch_add[ordering=Ordering.release](1)


def _fiber_cli_entry(
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var io_ptr = io_opaque.unsafe_bitcast[FiberIo[KqueueProactor]]()
    _fiber_cli_echo_fn(io_ptr[], arg)


def _bench_tcp_echo_fiber(
    payload_bytes: Int,
    conns: Int,
    rounds_per_conn: Int,
    clock: CalibratedClock,
    spy: _AllocSpy,
) raises -> BenchResult:
    var lp = _create_tcp_listener_raw(Int32(conns + 16))
    var lfd = lp[0]
    var port = lp[1]

    var proactor = KqueueProactor(ProactorConfig())
    var exec = FiberExecutor[KqueueProactor](
        proactor,
        max_cached_stacks=conns * 2 + 8,
        warm_stack_watermark=conns * 2 + 8,
    )

    var srv_bufs = alloc(Layout[UInt8](length=conns * payload_bytes))
    var tx_alloc = alloc(Layout[UInt8](length=payload_bytes))
    var rx_bufs = alloc(Layout[UInt8](length=conns * payload_bytes))
    var tx_ptr = tx_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    _fill_pattern(tx_ptr, payload_bytes, UInt8(0x71))

    var hist = HdrHistogram()
    var h_ptr = Pointer(to=hist).unsafe_origin_cast[MutUntrackedOrigin]()
    var done_cnt = Atomic[Int](0)
    var done_ptr = Pointer(to=done_cnt).unsafe_origin_cast[MutUntrackedOrigin]()
    var stop_flag = Atomic[UInt8](0)
    var stop_ptr = Pointer(to=stop_flag).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    var states = List[_FiberEchoConnState](capacity=conns)
    var t0_all: UInt64
    var t1_all: UInt64
    var allocs: UInt64
    var syscalls: Int
    var write_arms: Int

    try:
        for i in range(conns):
            var pair = _connect_blocking_pair(port, lfd)
            _ = set_nonblocking(pair[0])
            _ = set_nonblocking(pair[1])
            _ = proactor.adapter.fd_table.ensure_slot(
                pair[0], is_listener=False
            )
            _ = proactor.adapter.fd_table.ensure_slot(
                pair[1], is_listener=False
            )
            states.append(
                _FiberEchoConnState(
                    sfd=pair[0],
                    cfd=pair[1],
                    plen=payload_bytes,
                    rounds=rounds_per_conn,
                    srv_buf=srv_bufs.unsafe_ptr()
                    .unsafe_offset(i * payload_bytes)
                    .unsafe_origin_cast[MutUntrackedOrigin](),
                    cli_tx=tx_ptr,
                    cli_rx=rx_bufs.unsafe_ptr()
                    .unsafe_offset(i * payload_bytes)
                    .unsafe_origin_cast[MutUntrackedOrigin](),
                    hist=h_ptr,
                    clock=clock,
                    done_count=done_ptr,
                    stop_flag=stop_ptr,
                )
            )

        # Pre-warm `conns * 2` stacks (server + client fibers) into `StackPool`
        # so timed fiber spawn+run+recycle uses BL-12 embedded CB with 0 heap allocs.
        var warm_stacks = List[MutPointer[VirtualStack, MutUntrackedOrigin]](
            capacity=conns * 2
        )
        for _ in range(conns * 2):
            warm_stacks.append(exec.pool.acquire())
        for i in range(conns * 2):
            exec.pool.release(warm_stacks[i], reclaim=False)
        _ = warm_stacks^

        for i in range(conns):
            var sp = (
                Pointer(to=states[i])
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _ = exec.spawn_fiber(_fiber_srv_entry, sp)

        # Let server fibers register their initial recv waiters
        _ = exec.run_one_tick()
        var sc_before = proactor.kqueue_syscalls
        var wa_before = proactor.kqueue_write_arm_count
        spy.reset()

        t0_all = clock.now_raw()
        for i in range(conns):
            var sp = (
                Pointer(to=states[i])
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _ = exec.spawn_fiber(_fiber_cli_entry, sp)
        # Single-poll_and_wait idle loop (BL-12: eliminates redundant harvest_completions)
        exec.run_until_idle()
        t1_all = clock.now_raw()

        allocs = spy.count()
        syscalls = proactor.kqueue_syscalls - sc_before
        write_arms = proactor.kqueue_write_arm_count - wa_before
    finally:
        stop_flag.store[ordering=Ordering.release](1)
        exec.run_until_idle()
        for i in range(len(states)):
            _ = sys_close(states[i].sfd)
            _ = sys_close(states[i].cfd)
        _ = sys_close(lfd)
        _ = states^
        dealloc(srv_bufs^)
        dealloc(tx_alloc^)
        dealloc(rx_bufs^)

    return _make_result(
        String(t"TCP Echo {payload_bytes}B ({conns}c)"),
        "Layer-1 FiberIo",
        conns * rounds_per_conn,
        clock.elapsed_ns(t0_all, t1_all),
        hist,
        syscalls=syscalls,
        write_arms=write_arms,
        allocs=allocs,
        extra=String(t"conns={conns}"),
    )


# ===-----------------------------------------------------------------------===#
# Workload 2: HTTP/1.1 Pipelined Plaintext Server (Concurrent Connections)
# ===-----------------------------------------------------------------------===#


comptime HTTP_REQ: StaticString = (
    "GET /plaintext HTTP/1.1\r\nHost: localhost\r\n\r\n"
)
comptime HTTP_RESP: StaticString = (
    "HTTP/1.1 200 OK\r\nContent-Length: 13\r\n\r\nHello, World!"
)
comptime HTTP_PIPE_DEPTH: Int = 16


def _count_http_reqs(
    ptr: MutPointer[UInt8, MutUntrackedOrigin], length: Int, mut carry: Int
) -> Int:
    var count = 0
    var state = carry
    for i in range(length):
        var b = ptr[unsafe_offset=i]
        if state == 0:
            if b == 13:
                state = 1
        elif state == 1:
            if b == 10:
                state = 2
            elif b == 13:
                state = 1
            else:
                state = 0
        elif state == 2:
            if b == 13:
                state = 3
            else:
                state = 0
        else:
            if b == 10:
                count += 1
                state = 0
            elif b == 13:
                state = 1
            else:
                state = 0
    carry = state
    return count


struct _HttpSrvSlot(not Movable):
    var hdr: IntrusiveOpHeader
    var fd: Int32
    var carry: Int
    var rx: MutPointer[UInt8, MutUntrackedOrigin]
    var rx_cap: Int
    var resp_buf: ImmPointer[UInt8, MutUntrackedOrigin]
    var resp_unit: Int
    var send_off: Int
    var send_len: Int
    var proactor: MutPointer[KqueueProactor, MutUntrackedOrigin]
    var closed_cnt: MutPointer[Int, MutUntrackedOrigin]

    def __init__(
        out self,
        fd: Int32,
        rx: MutPointer[UInt8, MutUntrackedOrigin],
        rx_cap: Int,
        resp_buf: ImmPointer[UInt8, MutUntrackedOrigin],
        resp_unit: Int,
        proactor: MutPointer[KqueueProactor, MutUntrackedOrigin],
        closed_cnt: MutPointer[Int, MutUntrackedOrigin],
    ):
        self.hdr = IntrusiveOpHeader(OpKind.RECV, _http_srv_cb)
        self.fd = fd
        self.carry = 0
        self.rx = rx
        self.rx_cap = rx_cap
        self.resp_buf = resp_buf
        self.resp_unit = resp_unit
        self.send_off = 0
        self.send_len = 0
        self.proactor = proactor
        self.closed_cnt = closed_cnt


def _http_srv_cb(
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var s = op.unsafe_bitcast[_HttpSrvSlot]()
    if res <= 0:
        s[].closed_cnt[] += 1
        return
    if op[].op_kind == OpKind.RECV:
        var n_reqs = _count_http_reqs(s[].rx, Int(res), s[].carry)
        if n_reqs > 0:
            op[].op_kind = OpKind.SEND
            s[].send_off = 0
            s[].send_len = n_reqs * s[].resp_unit
            s[].proactor[].submit_send(
                op,
                s[].fd,
                s[].resp_buf,
                s[].send_len,
                worker,
            )
            return
        s[].proactor[].submit_recv(op, s[].fd, s[].rx, s[].rx_cap, worker)
    else:
        s[].send_off += Int(res)
        if s[].send_off < s[].send_len:
            s[].proactor[].submit_send(
                op,
                s[].fd,
                s[].resp_buf.unsafe_offset(s[].send_off),
                s[].send_len - s[].send_off,
                worker,
            )
            return
        op[].op_kind = OpKind.RECV
        s[].proactor[].submit_recv(op, s[].fd, s[].rx, s[].rx_cap, worker)


struct _HttpCliSlot(not Movable):
    var hdr: IntrusiveOpHeader
    var cfd: Int32
    var req_buf: ImmPointer[UInt8, MutUntrackedOrigin]
    var req_batch_len: Int
    var resp_batch_len: Int
    var c_off: Int
    var cli_phase: UInt8  # 0=sending, 1=recving, 2=done
    var cli_rx: MutPointer[UInt8, MutUntrackedOrigin]
    var batches_left: Int
    var t0_raw: UInt64
    var hist: MutPointer[HdrHistogram, MutUntrackedOrigin]
    var clock: CalibratedClock
    var proactor: MutPointer[KqueueProactor, MutUntrackedOrigin]
    var done_cnt: MutPointer[Int, MutUntrackedOrigin]

    def __init__(
        out self,
        cfd: Int32,
        req_buf: ImmPointer[UInt8, MutUntrackedOrigin],
        req_batch_len: Int,
        resp_batch_len: Int,
        cli_rx: MutPointer[UInt8, MutUntrackedOrigin],
        batches: Int,
        hist: MutPointer[HdrHistogram, MutUntrackedOrigin],
        clock: CalibratedClock,
        proactor: MutPointer[KqueueProactor, MutUntrackedOrigin],
        done_cnt: MutPointer[Int, MutUntrackedOrigin],
    ):
        self.hdr = IntrusiveOpHeader(OpKind.SEND, _http_cli_cb)
        self.cfd = cfd
        self.req_buf = req_buf
        self.req_batch_len = req_batch_len
        self.resp_batch_len = resp_batch_len
        self.c_off = 0
        self.cli_phase = 0
        self.cli_rx = cli_rx
        self.batches_left = batches
        self.t0_raw = 0
        self.hist = hist
        self.clock = clock
        self.proactor = proactor
        self.done_cnt = done_cnt


def _http_cli_cb(
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var s = op.unsafe_bitcast[_HttpCliSlot]()
    if res <= 0:
        s[].cli_phase = 2
        s[].done_cnt[] += 1
        return
    if s[].cli_phase == 0:
        s[].c_off += Int(res)
        if s[].c_off < s[].req_batch_len:
            s[].proactor[].submit_send(
                op,
                s[].cfd,
                s[].req_buf.unsafe_offset(s[].c_off),
                s[].req_batch_len - s[].c_off,
                worker,
            )
            return
        s[].cli_phase = 1
        s[].c_off = 0
        s[].proactor[].submit_recv(
            op, s[].cfd, s[].cli_rx, s[].resp_batch_len, worker
        )
    else:
        s[].c_off += Int(res)
        if s[].c_off < s[].resp_batch_len:
            s[].proactor[].submit_recv(
                op,
                s[].cfd,
                s[].cli_rx.unsafe_offset(s[].c_off),
                s[].resp_batch_len - s[].c_off,
                worker,
            )
            return
        var t1 = s[].clock.now_raw()
        # Honest batch RTT (full P=16 batch latency, NOT divided by 16!)
        s[].hist[].record(s[].clock.elapsed_ns(s[].t0_raw, t1))
        s[].batches_left -= 1
        if s[].batches_left <= 0:
            s[].cli_phase = 2
            s[].done_cnt[] += 1
            return
        s[].cli_phase = 0
        s[].c_off = 0
        s[].t0_raw = s[].clock.now_raw()
        s[].proactor[].submit_send(
            op, s[].cfd, s[].req_buf, s[].req_batch_len, worker
        )


def _fill_http_repeated(
    dst: MutPointer[UInt8, MutUntrackedOrigin],
    src: StaticString,
    repeats: Int,
):
    var st = String(src)
    var n = st.byte_length()
    var sp = st.unsafe_ptr()
    for r in range(repeats):
        for i in range(n):
            dst[unsafe_offset=r * n + i] = sp[unsafe_offset=i]


@fieldwise_init
struct _HttpSrvThreadArgs(Copyable, Movable):
    var sfds: MutPointer[Int32, MutUntrackedOrigin]
    var conns: Int
    var resp_buf: ImmPointer[UInt8, MutUntrackedOrigin]
    var resp_unit: Int
    var ready: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var stop: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var srv_syscalls: MutPointer[Int, MutUntrackedOrigin]
    var srv_write_arms: MutPointer[Int, MutUntrackedOrigin]


def _http_srv_thread_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    comptime if CompilationTarget.is_macos():
        _ = set_current_thread_qos(QOS_CLASS_USER_INTERACTIVE)
    elif CompilationTarget.is_linux():
        _ = set_current_thread_affinity(1)
    var a = arg.unsafe_bitcast[_HttpSrvThreadArgs]()
    var conns = a[].conns
    var rx_alloc = alloc(Layout[UInt8](length=conns * 4096))
    var slots_alloc = alloc(Layout[_HttpSrvSlot](length=conns))
    var slots = slots_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    var proactor = KqueueProactor(ProactorConfig())
    var env = _MacroL0Loop()
    var wh = WorkerHandle(
        shard_ptr=Pointer(to=env)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        now_ns_ptr=Pointer(to=env.now_ns)
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        shard_id=0,
        inline_depth=0,
        in_block_on=False,
        push_lifo_fn=_macro_push_lifo,
        push_fifo_fn=_macro_push_fifo,
        schedule_timer_fn=_macro_noop_timer_s,
        cancel_timer_fn=_macro_noop_timer_c,
    )
    var p_ptr = Pointer(to=proactor).unsafe_origin_cast[MutUntrackedOrigin]()
    var closed = 0
    var closed_ptr = Pointer(to=closed).unsafe_origin_cast[MutUntrackedOrigin]()
    var resp_imm = a[].resp_buf
    var resp_unit = a[].resp_unit

    for i in range(conns):
        var fd = a[].sfds[unsafe_offset=i]
        _ = set_nonblocking(fd)
        _ = proactor.adapter.fd_table.ensure_slot(fd, is_listener=False)
        var rxp = (
            rx_alloc.unsafe_ptr()
            .unsafe_offset(i * 4096)
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )

        def _mk_srv() {
            imm fd,
            imm rxp,
            imm resp_imm,
            imm resp_unit,
            imm p_ptr,
            imm closed_ptr,
        } -> _HttpSrvSlot:
            return _HttpSrvSlot(
                fd, rxp, 4096, resp_imm, resp_unit, p_ptr, closed_ptr
            )

        slots.unsafe_offset(i).unsafe_write(init_with=_mk_srv)
        proactor.submit_recv(
            Pointer(to=slots.unsafe_offset(i)[].hdr).unsafe_origin_cast[
                MutUntrackedOrigin
            ](),
            fd,
            rxp,
            4096,
            wh,
        )

    _ = proactor.flush_sq()
    a[].ready[].store[ordering=Ordering.release](UInt8(1))

    while (
        a[].stop[].load[ordering=Ordering.acquire]() == UInt8(0)
        and closed < conns
    ):
        _drain_macro_loop(env, wh)
        if (
            a[].stop[].load[ordering=Ordering.acquire]() != UInt8(0)
            or closed >= conns
        ):
            break
        _ = proactor.poll_and_wait(Optional(UInt64(1_000_000)), wh)
        _drain_macro_loop(env, wh)

    a[].srv_syscalls[] = proactor.kqueue_syscalls
    a[].srv_write_arms[] = proactor.kqueue_write_arm_count

    dealloc(slots_alloc^)
    dealloc(rx_alloc^)
    return arg


def _bench_http_pipelined(
    conns: Int,
    batches_per_conn: Int,
    clock: CalibratedClock,
    spy: _AllocSpy,
) raises -> BenchResult:
    """Honest 2-thread separate server+client HTTP/1.1 P16 benchmark.

    Reports true full-batch `batch_p50` / `batch_p99` / `batch_p99.9` / `batch_p99.99`
    distinctly from amortized per-request latency (`batch_p50 / 16`).
    """
    var lp = _create_tcp_listener_raw(Int32(conns + 16))
    var lfd = lp[0]
    var port = lp[1]

    var req_unit = String(HTTP_REQ).byte_length()
    var resp_unit = String(HTTP_RESP).byte_length()
    var req_batch = req_unit * HTTP_PIPE_DEPTH
    var resp_batch = resp_unit * HTTP_PIPE_DEPTH

    var req_alloc = alloc(Layout[UInt8](length=req_batch))
    var resp_alloc = alloc(Layout[UInt8](length=resp_batch * 4))
    _fill_http_repeated(
        req_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        HTTP_REQ,
        HTTP_PIPE_DEPTH,
    )
    _fill_http_repeated(
        resp_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        HTTP_RESP,
        HTTP_PIPE_DEPTH * 4,
    )

    var sfds_alloc = alloc(Layout[Int32](length=conns))
    var sfds = sfds_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var cfds = List[Int32](capacity=conns)
    var cli_rx_alloc = alloc(Layout[UInt8](length=conns * resp_batch))
    var cslots_alloc = alloc(Layout[_HttpCliSlot](length=conns))
    var cslots = cslots_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    var proactor = KqueueProactor(ProactorConfig())
    var env = _MacroL0Loop()
    var wh = WorkerHandle(
        shard_ptr=Pointer(to=env)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        now_ns_ptr=Pointer(to=env.now_ns)
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        shard_id=1,
        inline_depth=0,
        in_block_on=False,
        push_lifo_fn=_macro_push_lifo,
        push_fifo_fn=_macro_push_fifo,
        schedule_timer_fn=_macro_noop_timer_s,
        cancel_timer_fn=_macro_noop_timer_c,
    )
    var p_ptr = Pointer(to=proactor).unsafe_origin_cast[MutUntrackedOrigin]()
    var hist = HdrHistogram()
    var h_ptr = Pointer(to=hist).unsafe_origin_cast[MutUntrackedOrigin]()
    var done_cnt = 0
    var done_ptr = Pointer(to=done_cnt).unsafe_origin_cast[MutUntrackedOrigin]()
    var req_imm = (
        req_alloc.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var resp_imm = (
        resp_alloc.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )

    var ready = _PaddedAtomicU8()
    var stop = _PaddedAtomicU8()
    var srv_sc = 0
    var srv_wa = 0
    var sargs = _HttpSrvThreadArgs(
        sfds,
        conns,
        resp_imm,
        resp_unit,
        Pointer(to=ready.val).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=stop.val).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=srv_sc).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=srv_wa).unsafe_origin_cast[MutUntrackedOrigin](),
    )

    var t0_all: UInt64
    var t1_all: UInt64
    var allocs: UInt64
    var syscalls: Int
    var write_arms: Int
    var connected = 0

    try:
        for i in range(conns):
            var pair = _connect_blocking_pair(port, lfd)
            sfds[unsafe_offset=i] = pair[0]
            cfds.append(pair[1])
            connected += 1

        var srv_th = Thread.spawn(
            _http_srv_thread_entry,
            Pointer(to=sargs)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        while ready.val.load[ordering=Ordering.acquire]() == UInt8(0):
            cpu_relax()

        for i in range(conns):
            var cfd_v = cfds[i]
            _ = set_nonblocking(cfd_v)
            _ = proactor.adapter.fd_table.ensure_slot(cfd_v, is_listener=False)
            var crx = (
                cli_rx_alloc.unsafe_ptr()
                .unsafe_offset(i * resp_batch)
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )

            def _mk_cli() {
                imm cfd_v,
                imm req_imm,
                imm req_batch,
                imm resp_batch,
                imm crx,
                imm h_ptr,
                imm clock,
                imm p_ptr,
                imm done_ptr,
            } -> _HttpCliSlot:
                return _HttpCliSlot(
                    cfd_v,
                    req_imm,
                    req_batch,
                    resp_batch,
                    crx,
                    2,
                    h_ptr,
                    clock,
                    p_ptr,
                    done_ptr,
                )

            cslots.unsafe_offset(i).unsafe_write(init_with=_mk_cli)

        # Warmup 2 batches per connection across separate server+client threads
        for i in range(conns):
            var cp = cslots.unsafe_offset(i)
            cp[].t0_raw = clock.now_raw()
            proactor.submit_send(
                Pointer(to=cp[].hdr).unsafe_origin_cast[MutUntrackedOrigin](),
                cp[].cfd,
                cp[].req_buf,
                cp[].req_batch_len,
                wh,
            )
        while done_cnt < conns:
            _drain_macro_loop(env, wh)
            if done_cnt >= conns:
                break
            _ = proactor.poll_and_wait(Optional(UInt64(1_000_000)), wh)
            _drain_macro_loop(env, wh)

        hist.reset()
        done_cnt = 0
        var sc_before = proactor.kqueue_syscalls
        var wa_before = proactor.kqueue_write_arm_count
        spy.reset()

        t0_all = clock.now_raw()
        for i in range(conns):
            var cp = cslots.unsafe_offset(i)
            cp[].batches_left = batches_per_conn
            cp[].cli_phase = 0
            cp[].c_off = 0
            cp[].t0_raw = clock.now_raw()
            proactor.submit_send(
                Pointer(to=cp[].hdr).unsafe_origin_cast[MutUntrackedOrigin](),
                cp[].cfd,
                cp[].req_buf,
                cp[].req_batch_len,
                wh,
            )
        while done_cnt < conns:
            _drain_macro_loop(env, wh)
            if done_cnt >= conns:
                break
            _ = proactor.poll_and_wait(Optional(UInt64(1_000_000)), wh)
            _drain_macro_loop(env, wh)
        t1_all = clock.now_raw()

        allocs = spy.count()
        var cli_sc = proactor.kqueue_syscalls - sc_before
        var cli_wa = proactor.kqueue_write_arm_count - wa_before

        # Stop server thread cleanly outside timed + alloc_spy window
        stop.val.store[ordering=Ordering.release](UInt8(1))
        for i in range(len(cfds)):
            _ = sys_close(cfds[i])
        cfds.clear()
        _ = srv_th.join()
        _ = sargs
        _ = ready
        _ = stop
        for i in range(connected):
            _ = sys_close(sfds[unsafe_offset=i])
        connected = 0

        syscalls = cli_sc + srv_sc
        write_arms = cli_wa + srv_wa
    finally:
        for i in range(len(cfds)):
            _ = sys_close(cfds[i])
        for i in range(connected):
            _ = sys_close(sfds[unsafe_offset=i])
        _ = sargs
        _ = ready
        _ = stop
        _ = sys_close(lfd)
        dealloc(cslots_alloc^)
        dealloc(sfds_alloc^)
        dealloc(cli_rx_alloc^)
        dealloc(req_alloc^)
        dealloc(resp_alloc^)

    var batch_p50_us = Float64(hist.percentile_ns(50.0)) / 1000.0
    var amort_p50_us = batch_p50_us / Float64(HTTP_PIPE_DEPTH)
    return _make_result(
        String(t"HTTP/1.1 P16 2T ({conns}c)"),
        "Layer-0 Kqueue (batch)",
        conns * batches_per_conn * HTTP_PIPE_DEPTH,
        clock.elapsed_ns(t0_all, t1_all),
        hist,
        syscalls=syscalls,
        write_arms=write_arms,
        allocs=allocs,
        extra=String(
            t"2T;conns={conns};pipe={HTTP_PIPE_DEPTH};amort_p50_us={amort_p50_us}"
        ),
    )


# ===-----------------------------------------------------------------------===#
# Workload 3: 90/10 Skewed Hot-Core Stress (`!Send` TPC vs Idle `Send` Steal)
# ===-----------------------------------------------------------------------===#


struct _SkewTask(not Movable):
    var header: IntrusiveOpHeader
    var submit_raw: UInt64
    var complete_raw: UInt64
    var executed_by: UInt16
    var work_iters: Int
    var done_cnt: MutPointer[Atomic[Int], MutUntrackedOrigin]

    def __init__(
        out self,
        work_iters: Int,
        done_cnt: MutPointer[Atomic[Int], MutUntrackedOrigin],
    ):
        self.header = IntrusiveOpHeader(OpKind.TASK, _skew_task_cb)
        self.submit_raw = 0
        self.complete_raw = 0
        self.executed_by = 0
        self.work_iters = work_iters
        self.done_cnt = done_cnt


def _skew_task_cb(
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var t = op.unsafe_bitcast[_SkewTask]()
    var acc: UInt64 = 0x9E3779B97F4A7C15
    var iters = t[].work_iters
    for i in range(iters):
        acc = acc * UInt64(6364136223846793005) + UInt64(i + 1)
    if acc == 0:
        op[].user_tag = 1
    t[].executed_by = worker.shard_id
    t[].complete_raw = CalibratedClock.now_raw()
    op[].state = OpStateCode.DONE
    _ = t[].done_cnt[].fetch_add[ordering=Ordering.release](1)


def _run_skew_stress(
    stealable: Bool, clock: CalibratedClock
) raises -> BenchResult:
    comptime NUM_TASKS: Int = 2000
    comptime WORK_ITERS: Int = 6000

    var cfg = RuntimeConfig()
    cfg.num_p_shards = 4
    cfg.num_e_workers = 0
    cfg.enable_heartbeat = False
    var rt = Runtime[SimProactor](cfg)

    var done_cnt = Atomic[Int](0)
    var done_ptr = Pointer(to=done_cnt).unsafe_origin_cast[MutUntrackedOrigin]()
    var tasks_alloc = alloc(Layout[_SkewTask](length=NUM_TASKS))
    var tasks = tasks_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    for i in range(NUM_TASKS):

        def _mk_t() {imm done_ptr} -> _SkewTask:
            return _SkewTask(WORK_ITERS, done_ptr)

        tasks.unsafe_offset(i).unsafe_write(init_with=_mk_t)

    var hist = HdrHistogram()
    var stolen_from_hot = 0
    var hot_submitted = 0
    var t0_all: UInt64
    var t1_all: UInt64

    try:
        rt.start()
        # Allow sibling shards to settle into idle state
        sleep(0.002)

        t0_all = clock.now_raw()
        for i in range(NUM_TASKS):
            # 90% hot shard 0, 10% shards 1..3
            var target = 0 if (i % 10) < 9 else ((i % 3) + 1)
            var tp = tasks.unsafe_offset(i)
            tp[].submit_raw = clock.now_raw()
            var hdr_ptr = Pointer(to=tp[].header).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            if stealable:
                rt.submit_send_task(target, hdr_ptr)
            else:
                rt.submit_local_task(target, hdr_ptr)

        while done_cnt.load[ordering=Ordering.acquire]() < NUM_TASKS:
            cpu_relax()
        t1_all = clock.now_raw()

        for i in range(NUM_TASKS):
            var tp = tasks.unsafe_offset(i)
            var lat = clock.elapsed_ns(tp[].submit_raw, tp[].complete_raw)
            hist.record(lat)
            if (i % 10) < 9:
                hot_submitted += 1
                if tp[].executed_by != 0:
                    stolen_from_hot += 1

        rt.shutdown()
    finally:
        dealloc(tasks_alloc^)
        _ = rt^

    var label = "Idle Send Steal" if stealable else "Strict !Send TPC"
    return _make_result(
        "90/10 Skewed Hot-Core",
        label,
        NUM_TASKS,
        clock.elapsed_ns(t0_all, t1_all),
        hist,
        extra=String(t"stolen={stolen_from_hot}/{hot_submitted}"),
    )


# ===-----------------------------------------------------------------------===#
# Workload 4: Heartbeat Tree-Sum & Parallel Quicksort
#   - Sequential vs Heartbeat ComputeCtx vs POSIX pthread Pool
# ===-----------------------------------------------------------------------===#


def _leaf_work_sum(lo: Int, hi: Int) -> Int64:
    var s: Int64 = 0
    for i in range(lo, hi):
        s += Int64(i)
        s = inlined_assembly[
            "", Int64, constraints="=r,0", has_side_effect=True
        ](s)
    return s


def _treesum_seq(lo: Int, hi: Int) -> Int64:
    if hi - lo <= 128:
        return _leaf_work_sum(lo, hi)
    var mid = lo + (hi - lo) // 2
    return _treesum_seq(lo, mid) + _treesum_seq(mid, hi)


@fieldwise_init
struct _MacroTreeRange(Copyable, Deinitable, Movable):
    var lo: Int
    var hi: Int


def _treesum_hb_recurse(mut ctx: ComputeCtx, r: _MacroTreeRange) -> Int64:
    """Runtime-recursive Tree-Sum using `join_recurse` (zero `[depth]` hacks).
    """
    if r.hi - r.lo <= 128:
        return _leaf_work_sum(r.lo, r.hi)
    var mid = r.lo + (r.hi - r.lo) // 2
    var res = ctx.join_recurse(
        _treesum_hb_recurse,
        _MacroTreeRange(r.lo, mid),
        _MacroTreeRange(mid, r.hi),
    )
    return res[0] + res[1]


@inline(.always)
def _insertion_sort(
    arr: MutPointer[UInt64, MutUntrackedOrigin], lo: Int, hi: Int
):
    for i in range(lo + 1, hi):
        var key = arr[unsafe_offset=i]
        var j = i - 1
        while j >= lo and arr[unsafe_offset=j] > key:
            arr[unsafe_offset=j + 1] = arr[unsafe_offset=j]
            j -= 1
        arr[unsafe_offset=j + 1] = key


@inline(.always)
def _partition(
    arr: MutPointer[UInt64, MutUntrackedOrigin], lo: Int, hi: Int
) -> Int:
    var mid = lo + (hi - lo) // 2
    var pivot = arr[unsafe_offset=mid]
    arr[unsafe_offset=mid] = arr[unsafe_offset=hi - 1]
    arr[unsafe_offset=hi - 1] = pivot
    var store = lo
    for i in range(lo, hi - 1):
        if arr[unsafe_offset=i] <= pivot:
            var tmp = arr[unsafe_offset=store]
            arr[unsafe_offset=store] = arr[unsafe_offset=i]
            arr[unsafe_offset=i] = tmp
            store += 1
    var tmp2 = arr[unsafe_offset=store]
    arr[unsafe_offset=store] = arr[unsafe_offset=hi - 1]
    arr[unsafe_offset=hi - 1] = tmp2
    return store


def _qsort_seq(arr: MutPointer[UInt64, MutUntrackedOrigin], lo: Int, hi: Int):
    if hi - lo <= 32:
        _insertion_sort(arr, lo, hi)
        return
    var p = _partition(arr, lo, hi)
    _qsort_seq(arr, lo, p)
    _qsort_seq(arr, p + 1, hi)


def _qsort_hb_recurse(
    mut ctx: ComputeCtx, data: Span[UInt64, MutUntrackedOrigin]
) -> Int:
    """Runtime-recursive Quicksort using `split_disjoint_mut` + `join_recurse`.
    """
    var n = len(data)
    var base = data.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    if n <= 1024:
        _qsort_seq(base, 0, n)
        return 0
    var p = _partition(base, 0, n)
    var (left_sp, right_sp) = split_disjoint_mut(data, p, p + 1)
    _ = ctx.join_recurse(_qsort_hb_recurse, left_sp, right_sp)
    return 0


@fieldwise_init
struct _HbPoolArgs(Copyable, Movable):
    var local_slot: MutPointer[ComputeWorkerSlot, MutUntrackedOrigin]
    var all_slots: MutPointer[ComputeWorkerSlot, MutUntrackedOrigin]
    var num_workers: Int
    var worker_id: UInt16
    var stop: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var idle_workers: MutPointer[Atomic[Int], MutUntrackedOrigin]


def _hb_pool_worker_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    comptime if CompilationTarget.is_macos():
        _ = set_current_thread_qos(QOS_CLASS_USER_INITIATED)
    var a = arg.unsafe_bitcast[_HbPoolArgs]()
    var ctx = ComputeCtx(
        a[].local_slot,
        a[].all_slots,
        a[].num_workers,
        a[].idle_workers,
        a[].worker_id,
    )
    _ = a[].idle_workers[].fetch_add[ordering=Ordering.release](1)
    while a[].stop[].load[ordering=Ordering.acquire]() == UInt8(0):
        if not ctx.try_steal_any(adjust_idle=True):
            cpu_relax()
    _ = a[].idle_workers[].fetch_sub[ordering=Ordering.release](1)
    return arg


struct _PosixComputeJob(Copyable, Defaultable, Movable):
    var kind: UInt8  # 0=treesum, 1=qsort
    var lo: Int
    var hi: Int
    var arr: MutPointer[UInt64, MutUntrackedOrigin]
    var partial_sum: MutPointer[Atomic[Int64], MutUntrackedOrigin]
    var done_cnt: MutPointer[Atomic[Int], MutUntrackedOrigin]

    def __init__(out self):
        self.kind = 0
        self.lo = 0
        self.hi = 0
        self.arr = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=8)
        self.partial_sum = MutPointer[Atomic[Int64], MutUntrackedOrigin](
            unsafe_from_address=8
        )
        self.done_cnt = MutPointer[Atomic[Int], MutUntrackedOrigin](
            unsafe_from_address=8
        )


struct _PosixPoolState(Defaultable, not Movable):
    var lock: Atomic[UInt64]
    var next_idx: Int
    var total_jobs: Int
    var jobs: List[_PosixComputeJob]
    var stop: Atomic[UInt8]

    def __init__(out self):
        self.lock = Atomic[UInt64](0)
        self.next_idx = 0
        self.total_jobs = 0
        self.jobs = List[_PosixComputeJob]()
        self.stop = Atomic[UInt8](0)


def _posix_pool_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    comptime if CompilationTarget.is_macos():
        _ = set_current_thread_qos(QOS_CLASS_USER_INITIATED)
    var pool = arg.unsafe_bitcast[_PosixPoolState]()
    while True:
        var has_job = False
        var job = _PosixComputeJob()
        var exp: UInt64 = 0
        while not pool[].lock.compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.relaxed,
        ](exp, 1):
            exp = 0
            cpu_relax()
        if pool[].next_idx < pool[].total_jobs:
            job = pool[].jobs[pool[].next_idx].copy()
            pool[].next_idx += 1
            has_job = True
        pool[].lock.store[ordering=Ordering.release](0)

        if has_job:
            if job.kind == 0:
                var s = _treesum_seq(job.lo, job.hi)
                _ = job.partial_sum[].fetch_add[ordering=Ordering.relaxed](s)
            else:
                _qsort_seq(job.arr, job.lo, job.hi)
            _ = job.done_cnt[].fetch_add[ordering=Ordering.release](1)
        else:
            if pool[].stop.load[ordering=Ordering.acquire]() != 0:
                break
            cpu_relax()
    return arg


def _run_compute_benchmarks(
    clock: CalibratedClock, mut results: List[BenchResult]
) raises:
    verify_heartbeat_abi()
    comptime TREE_N: Int = 16_777_216
    comptime QSORT_N: Int = 262_144
    comptime ITERS: Int = 8
    var num_workers = detect_p_core_count()
    if num_workers > 4:
        num_workers = 4
    if num_workers < 2:
        num_workers = 2

    var expected_sum = Int64(TREE_N) * Int64(TREE_N - 1) // 2

    # Pre-allocate Quicksort arrays outside timed sections
    var master_raw = alloc(Layout[UInt64](length=QSORT_N)).unsafe_leak()
    var work_raw = alloc(Layout[UInt64](length=QSORT_N)).unsafe_leak()
    var tmp_raw = alloc(Layout[UInt64](length=QSORT_N)).unsafe_leak()
    var master_ptr = master_raw.unsafe_origin_cast[MutUntrackedOrigin]()
    var work_ptr = work_raw.unsafe_origin_cast[MutUntrackedOrigin]()
    var tmp_ptr = tmp_raw.unsafe_origin_cast[MutUntrackedOrigin]()
    var rng = Xoshiro256StarStar(0xDEADBEEFCAFE1234)
    for i in range(QSORT_N):
        master_ptr[unsafe_offset=i] = rng.next_u64()

    # -------------------------------------------------------------------------
    # Phase A: Sequential Baselines (0 background spinner threads)
    # -------------------------------------------------------------------------
    var hist_ts_seq = HdrHistogram()
    var t0_ts_seq = clock.now_raw()
    for _ in range(ITERS):
        var t0 = clock.now_raw()
        var s = _treesum_seq(0, TREE_N)
        var t1 = clock.now_raw()
        if s != expected_sum:
            raise Error("TreeSum seq mismatch")
        hist_ts_seq.record(clock.elapsed_ns(t0, t1))
    var t1_ts_seq = clock.now_raw()
    var ts_seq_wall_ns = clock.elapsed_ns(t0_ts_seq, t1_ts_seq)
    var res_ts_seq = _make_result(
        String(t"Tree-Sum ({TREE_N} nodes)"),
        "Sequential",
        ITERS,
        ts_seq_wall_ns,
        hist_ts_seq,
    )

    var hist_qs_seq = HdrHistogram()
    var qs_seq_ns_total: UInt64 = 0
    for _ in range(ITERS):
        for i in range(QSORT_N):
            work_ptr[unsafe_offset=i] = master_ptr[unsafe_offset=i]
        var t0 = clock.now_raw()
        _qsort_seq(work_ptr, 0, QSORT_N)
        var t1 = clock.now_raw()
        var dt = clock.elapsed_ns(t0, t1)
        qs_seq_ns_total += dt
        hist_qs_seq.record(dt)
    for i in range(1, QSORT_N):
        if work_ptr[unsafe_offset=i] < work_ptr[unsafe_offset=i - 1]:
            raise Error("Quicksort seq unsorted")
    var res_qs_seq = _make_result(
        String(t"Parallel Quicksort ({QSORT_N})"),
        "Sequential",
        ITERS,
        qs_seq_ns_total,
        hist_qs_seq,
    )

    # -------------------------------------------------------------------------
    # Phase B: Heartbeat ComputeCtx (128B deque + join_recurse, dedicated cores)
    # -------------------------------------------------------------------------
    var slots_raw = alloc(
        Layout[ComputeWorkerSlot](length=num_workers)
    ).unsafe_leak()
    var slots_base = slots_raw.unsafe_origin_cast[MutUntrackedOrigin]()
    for w in range(num_workers):

        def _mk_slot() -> ComputeWorkerSlot:
            return ComputeWorkerSlot()

        slots_base.unsafe_offset(w).unsafe_write(init_with=_mk_slot)

    var idle_workers = _PaddedAtomicInt()
    var stop_hb = _PaddedAtomicU8()
    var idle_ptr = Pointer(to=idle_workers.val).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var stop_ptr = Pointer(to=stop_hb.val).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    var w_args = List[_HbPoolArgs](capacity=num_workers - 1)
    var w_threads = List[Thread](capacity=num_workers - 1)
    for w in range(1, num_workers):
        w_args.append(
            _HbPoolArgs(
                slots_base.unsafe_offset(w),
                slots_base,
                num_workers,
                UInt16(w),
                stop_ptr,
                idle_ptr,
            )
        )
    for i in range(num_workers - 1):
        w_threads.append(
            Thread.spawn(
                _hb_pool_worker_entry,
                Pointer(to=w_args[i])
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin](),
            )
        )

    while idle_workers.val.load[ordering=Ordering.acquire]() < (
        num_workers - 1
    ):
        cpu_relax()

    var main_ctx = ComputeCtx(
        slots_base, slots_base, num_workers, idle_ptr, UInt16(0)
    )
    # Warmup 1 pass
    if (
        _treesum_hb_recurse(main_ctx, _MacroTreeRange(0, TREE_N))
        != expected_sum
    ):
        raise Error("TreeSum Heartbeat warmup mismatch")

    var ts_promo_before = main_ctx.promoted_count()
    var hist_ts_hb = HdrHistogram()
    var t0_ts_hb = clock.now_raw()
    for _ in range(ITERS):
        var t0 = clock.now_raw()
        var s = _treesum_hb_recurse(main_ctx, _MacroTreeRange(0, TREE_N))
        var t1 = clock.now_raw()
        if s != expected_sum:
            raise Error("TreeSum Heartbeat mismatch")
        hist_ts_hb.record(clock.elapsed_ns(t0, t1))
    var t1_ts_hb = clock.now_raw()
    var ts_hb_wall_ns = clock.elapsed_ns(t0_ts_hb, t1_ts_hb)
    var ts_speedup = (
        Float64(ts_seq_wall_ns) / Float64(ts_hb_wall_ns) if ts_hb_wall_ns
        > 0 else 0.0
    )
    var res_ts_hb = _make_result(
        String(t"Tree-Sum ({TREE_N} nodes)"),
        "Heartbeat join_recurse",
        ITERS,
        ts_hb_wall_ns,
        hist_ts_hb,
        extra=String(
            t"workers={num_workers};promoted={main_ctx.promoted_count() - ts_promo_before};speedup={ts_speedup}x"
        ),
    )

    var hist_qs_hb = HdrHistogram()
    var promo_before = main_ctx.promoted_count()
    var qs_hb_ns_total: UInt64 = 0
    for _ in range(ITERS):
        for i in range(QSORT_N):
            work_ptr[unsafe_offset=i] = master_ptr[unsafe_offset=i]
        var work_sp = Span[UInt64, MutUntrackedOrigin](
            unsafe_ptr=work_ptr, length=QSORT_N
        )
        var t0 = clock.now_raw()
        _ = _qsort_hb_recurse(main_ctx, work_sp)
        var t1 = clock.now_raw()
        var dt = clock.elapsed_ns(t0, t1)
        qs_hb_ns_total += dt
        hist_qs_hb.record(dt)
    for i in range(1, QSORT_N):
        if work_ptr[unsafe_offset=i] < work_ptr[unsafe_offset=i - 1]:
            raise Error("Quicksort Heartbeat unsorted")
    var qs_speedup = (
        Float64(qs_seq_ns_total) / Float64(qs_hb_ns_total) if qs_hb_ns_total
        > 0 else 0.0
    )
    var res_qs_hb = _make_result(
        String(t"Parallel Quicksort ({QSORT_N})"),
        "Heartbeat join_recurse",
        ITERS,
        qs_hb_ns_total,
        hist_qs_hb,
        extra=String(
            t"workers={num_workers};promoted={main_ctx.promoted_count() - promo_before};speedup={qs_speedup}x"
        ),
    )

    # Stop & join Heartbeat worker threads BEFORE starting POSIX pthread pool
    # so the two busy-spinning thread pools never contend for the same P-cores!
    stop_hb.val.store[ordering=Ordering.release](UInt8(1))
    for i in range(num_workers - 1):
        _ = w_threads[i].join()
    _ = w_args^
    _ = idle_workers
    _ = stop_hb
    for w in range(num_workers):
        slots_base.unsafe_offset(w).unsafe_deinit_pointee()
    dealloc(
        Allocation(
            unsafe_owned_ptr=slots_raw,
            layout=Layout[ComputeWorkerSlot](length=num_workers),
        )
    )

    # -------------------------------------------------------------------------
    # Phase C: POSIX pthread Pool Baselines (dedicated cores)
    # -------------------------------------------------------------------------
    var pool_raw = alloc(Layout[_PosixPoolState](length=1)).unsafe_leak()
    var pool = pool_raw.unsafe_origin_cast[MutUntrackedOrigin]()

    def _mk_pool() -> _PosixPoolState:
        return _PosixPoolState()

    pool.unsafe_write(init_with=_mk_pool)
    var p_threads = List[Thread](capacity=num_workers)
    for _ in range(num_workers):
        p_threads.append(
            Thread.spawn(
                _posix_pool_entry,
                pool.unsafe_bitcast[NoneType](),
            )
        )

    var hist_ts_pp = HdrHistogram()
    comptime PP_CHUNKS: Int = 32
    var chunk_sz = TREE_N // PP_CHUNKS
    var t0_ts_pp = clock.now_raw()
    for _ in range(ITERS):
        var part_sum = Atomic[Int64](0)
        var done_jobs = Atomic[Int](0)
        var ps_ptr = Pointer(to=part_sum).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var dj_ptr = Pointer(to=done_jobs).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var t0 = clock.now_raw()
        var exp: UInt64 = 0
        while not pool[].lock.compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.relaxed,
        ](exp, 1):
            exp = 0
            cpu_relax()
        pool[].jobs.clear()
        for c in range(PP_CHUNKS):
            var j = _PosixComputeJob()
            j.kind = 0
            j.lo = c * chunk_sz
            j.hi = (c + 1) * chunk_sz if c < PP_CHUNKS - 1 else TREE_N
            j.partial_sum = ps_ptr
            j.done_cnt = dj_ptr
            pool[].jobs.append(j^)
        pool[].next_idx = 0
        pool[].total_jobs = PP_CHUNKS
        pool[].lock.store[ordering=Ordering.release](0)

        while done_jobs.load[ordering=Ordering.acquire]() < PP_CHUNKS:
            cpu_relax()
        var t1 = clock.now_raw()
        if part_sum.load[ordering=Ordering.acquire]() != expected_sum:
            raise Error("TreeSum pthread pool mismatch")
        hist_ts_pp.record(clock.elapsed_ns(t0, t1))
    var t1_ts_pp = clock.now_raw()
    var res_ts_pp = _make_result(
        String(t"Tree-Sum ({TREE_N} nodes)"),
        "POSIX pthread Pool",
        ITERS,
        clock.elapsed_ns(t0_ts_pp, t1_ts_pp),
        hist_ts_pp,
    )

    var hist_qs_pp = HdrHistogram()
    var qs_pp_ns_total: UInt64 = 0
    for _ in range(ITERS):
        for i in range(QSORT_N):
            work_ptr[unsafe_offset=i] = master_ptr[unsafe_offset=i]
        var done_jobs = Atomic[Int](0)
        var dj_ptr = Pointer(to=done_jobs).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var qchunk = QSORT_N // num_workers
        var t0 = clock.now_raw()
        var exp: UInt64 = 0
        while not pool[].lock.compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.relaxed,
        ](exp, 1):
            exp = 0
            cpu_relax()
        pool[].jobs.clear()
        for w in range(num_workers):
            var j = _PosixComputeJob()
            j.kind = 1
            j.lo = w * qchunk
            j.hi = (w + 1) * qchunk if w < num_workers - 1 else QSORT_N
            j.arr = work_ptr
            j.done_cnt = dj_ptr
            pool[].jobs.append(j^)
        pool[].next_idx = 0
        pool[].total_jobs = num_workers
        pool[].lock.store[ordering=Ordering.release](0)
        while done_jobs.load[ordering=Ordering.acquire]() < num_workers:
            cpu_relax()
        if num_workers == 4:
            var bounds0 = 0
            var bounds1 = qchunk
            var bounds2 = 2 * qchunk
            var bounds3 = 3 * qchunk
            var bounds4 = QSORT_N
            var p0 = bounds0
            var p1 = bounds1
            var out_k = 0
            while p0 < bounds1 and p1 < bounds2:
                if work_ptr[unsafe_offset=p0] <= work_ptr[unsafe_offset=p1]:
                    tmp_ptr[unsafe_offset=out_k] = work_ptr[unsafe_offset=p0]
                    p0 += 1
                else:
                    tmp_ptr[unsafe_offset=out_k] = work_ptr[unsafe_offset=p1]
                    p1 += 1
                out_k += 1
            while p0 < bounds1:
                tmp_ptr[unsafe_offset=out_k] = work_ptr[unsafe_offset=p0]
                p0 += 1
                out_k += 1
            while p1 < bounds2:
                tmp_ptr[unsafe_offset=out_k] = work_ptr[unsafe_offset=p1]
                p1 += 1
                out_k += 1

            var p2 = bounds2
            var p3 = bounds3
            while p2 < bounds3 and p3 < bounds4:
                if work_ptr[unsafe_offset=p2] <= work_ptr[unsafe_offset=p3]:
                    tmp_ptr[unsafe_offset=out_k] = work_ptr[unsafe_offset=p2]
                    p2 += 1
                else:
                    tmp_ptr[unsafe_offset=out_k] = work_ptr[unsafe_offset=p3]
                    p3 += 1
                out_k += 1
            while p2 < bounds3:
                tmp_ptr[unsafe_offset=out_k] = work_ptr[unsafe_offset=p2]
                p2 += 1
                out_k += 1
            while p3 < bounds4:
                tmp_ptr[unsafe_offset=out_k] = work_ptr[unsafe_offset=p3]
                p3 += 1
                out_k += 1

            var m0 = 0
            var m1 = bounds2
            var wk = 0
            while m0 < bounds2 and m1 < bounds4:
                if tmp_ptr[unsafe_offset=m0] <= tmp_ptr[unsafe_offset=m1]:
                    work_ptr[unsafe_offset=wk] = tmp_ptr[unsafe_offset=m0]
                    m0 += 1
                else:
                    work_ptr[unsafe_offset=wk] = tmp_ptr[unsafe_offset=m1]
                    m1 += 1
                wk += 1
            while m0 < bounds2:
                work_ptr[unsafe_offset=wk] = tmp_ptr[unsafe_offset=m0]
                m0 += 1
                wk += 1
            while m1 < bounds4:
                work_ptr[unsafe_offset=wk] = tmp_ptr[unsafe_offset=m1]
                m1 += 1
                wk += 1
        else:
            _qsort_seq(work_ptr, 0, QSORT_N)
        var t1 = clock.now_raw()
        var dt = clock.elapsed_ns(t0, t1)
        qs_pp_ns_total += dt
        hist_qs_pp.record(dt)
    for i in range(1, QSORT_N):
        if work_ptr[unsafe_offset=i] < work_ptr[unsafe_offset=i - 1]:
            raise Error("Quicksort pthread unsorted")
    var res_qs_pp = _make_result(
        String(t"Parallel Quicksort ({QSORT_N})"),
        "POSIX pthread Pool",
        ITERS,
        qs_pp_ns_total,
        hist_qs_pp,
    )

    pool[].stop.store[ordering=Ordering.release](1)
    for i in range(num_workers):
        _ = p_threads[i].join()
    pool.unsafe_deinit_pointee()
    dealloc(
        Allocation(
            unsafe_owned_ptr=pool, layout=Layout[_PosixPoolState](length=1)
        )
    )
    dealloc(
        Allocation(
            unsafe_owned_ptr=tmp_raw, layout=Layout[UInt64](length=QSORT_N)
        )
    )
    dealloc(
        Allocation(
            unsafe_owned_ptr=master_raw, layout=Layout[UInt64](length=QSORT_N)
        )
    )
    dealloc(
        Allocation(
            unsafe_owned_ptr=work_raw, layout=Layout[UInt64](length=QSORT_N)
        )
    )

    results.append(res_ts_seq^)
    results.append(res_ts_hb^)
    results.append(res_ts_pp^)
    results.append(res_qs_seq^)
    results.append(res_qs_hb^)
    results.append(res_qs_pp^)


# ===-----------------------------------------------------------------------===#
# Output Formatters (Table + CSV + JSON)
# ===-----------------------------------------------------------------------===#


def _print_reports(ref results: List[BenchResult]):
    print("=== Perno Phase 6 Macrobenchmark Summary ===")
    print(
        "Workload                         | Variant              |"
        " QPS        | p50(us) | p99(us) | p99.9(us) | p99.99(us) |"
        " RSS(KB) | Syscalls | Allocs | Extra"
    )
    print(
        "---------------------------------+----------------------+"
        "------------+---------+---------+-----------+------------+"
        "---------+----------+--------+------------------"
    )
    for i in range(len(results)):
        ref r = results[i]
        print(
            t"{r.suite} | {r.variant} | {Int(r.qps)} | {r.p50_us} | {r.p99_us}"
            t" | {r.p999_us} | {r.p9999_us} | {r.rss_kb} | {r.syscalls}"
            t" | {r.allocs} | {r.extra}"
        )

    print("\nCSV_BEGIN")
    print(
        "suite,variant,qps,p50_us,p99_us,p999_us,p9999_us,wall_ms,rss_kb,syscalls,write_arms,allocs,extra"
    )
    for i in range(len(results)):
        ref r = results[i]
        print(
            t"{r.suite},{r.variant},{Int(r.qps)},{r.p50_us},{r.p99_us},{r.p999_us},{r.p9999_us},{r.wall_ms},{r.rss_kb},{r.syscalls},{r.write_arms},{r.allocs},{r.extra}"
        )
    print("CSV_END")

    print("\nJSON_BEGIN")
    print("[")
    for i in range(len(results)):
        ref r = results[i]
        var comma = "," if i + 1 < len(results) else ""
        print(
            t'  {{"suite": "{r.suite}", "variant": "{r.variant}",'
            t' "qps": {Int(r.qps)}, "p50_us": {r.p50_us},'
            t' "p99_us": {r.p99_us}, "p999_us": {r.p999_us},'
            t' "p9999_us": {r.p9999_us}, "wall_ms": {r.wall_ms},'
            t' "rss_kb": {r.rss_kb}, "syscalls": {r.syscalls},'
            t' "write_arms": {r.write_arms}, "allocs": {r.allocs},'
            t' "extra": "{r.extra}"}}{comma}'
        )
    print("]")
    print("JSON_END")


# ===-----------------------------------------------------------------------===#
# Main Entry Point
# ===-----------------------------------------------------------------------===#


def main() raises:
    comptime if CompilationTarget.is_macos():
        _ = set_current_thread_qos(QOS_CLASS_USER_INITIATED)
    elif CompilationTarget.is_linux():
        _ = set_current_thread_affinity(0)

    var clock = CalibratedClock()
    var spy = _AllocSpy()
    var results = List[BenchResult]()

    comptime if CompilationTarget.is_macos():
        # Workload 1: TCP Echo across 64B, 1KB, 64KB with matched concurrent connections
        results.append(_bench_tcp_echo_l0(64, 64, 200, clock, spy))
        results.append(_bench_tcp_echo_fiber(64, 64, 200, clock, spy))
        results.append(_bench_tcp_echo_posix(64, 64, 200, clock))

        results.append(_bench_tcp_echo_l0(1024, 64, 200, clock, spy))
        results.append(_bench_tcp_echo_fiber(1024, 64, 200, clock, spy))
        results.append(_bench_tcp_echo_posix(1024, 64, 200, clock))

        results.append(_bench_tcp_echo_l0(65536, 32, 80, clock, spy))
        results.append(_bench_tcp_echo_fiber(65536, 32, 80, clock, spy))
        results.append(_bench_tcp_echo_posix(65536, 32, 80, clock))

        # Workload 2: Honest 2-Thread Separate Server+Client HTTP/1.1 P16 (32c & 1c)
        results.append(_bench_http_pipelined(32, 250, clock, spy))
        results.append(_bench_http_pipelined(1, 4000, clock, spy))

    # Workload 3: 90/10 Skewed Hot-Core Stress
    results.append(_run_skew_stress(False, clock))
    results.append(_run_skew_stress(True, clock))

    # Workload 4: Fine-Grained Heartbeat Tree-Sum & Parallel Quicksort
    _run_compute_benchmarks(clock, results)

    var ctx_sw = _current_ctx_switches()
    _print_reports(results)
    print(
        t"Process context switches: voluntary={ctx_sw[0]},"
        t" involuntary={ctx_sw[1]}, peak_rss_kb={_current_rss_kb()},"
        t" alloc_spy_active={spy.active}"
    )
