from std.collections import Array, List
from std.memory import MutOpaquePointer, MutPointer, OwnedPointer, Pointer
from std.os import getenv
from std.sys import CompilationTarget
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    TimerNode,
    WorkerHandle,
)
from perno.core.linear import BufLease, InFlightOp, OwnedInFlightOp
from perno.fiber.executor import FiberExecutor, FiberIo
from perno.io.dns import connect_host, resolve_host
from perno.io.fs import File
from perno.io.tcp import SockAddr, TcpListener, TcpStream
from perno.io.traits import Io, IoGroup, ProactorIo
from perno.io.udp import UdpSocket
from perno.mem.arena import CancelQuarantine
from perno.mem.clock import CalibratedClock
from perno.mem.slab import StatsSlabAllocator
from perno.mem.wheel import TICK_NS, TimingWheel
from perno.proactor import DefaultProactor
from perno.proactor.sim import (
    SIM_ERR_NOSPC,
    SimCluster,
    SimFaultConfig,
    SimProactor,
    SimWorld,
    read_dst_fault_mask,
    read_dst_seed,
    shrink_fault_mask,
    shrink_fault_sequence,
)
from perno.proactor.traits import (
    FAULT_ALL,
    FAULT_DNS,
    FAULT_ENOBUFS,
    FAULT_REORDER,
    FAULT_SHORT_IO,
    FAULT_TAIL_SPIKE,
    ProactorConfig,
)
from perno.sys.socket import (
    AF_INET,
    AF_INET6,
    AF_UNSPEC,
    O_CREAT,
    O_RDWR,
    SHUT_WR,
)
from perno.sched.worker import CoreShard
from perno.spi import (
    ComputeCtx,
    SimShardWorld,
    SimShardWorldConfig,
    TaskPriority,
)


comptime NUM_DST_SEEDS: Int = 10_240


struct _SimHarness(not Movable):
    var wheel: TimingWheel
    var now_ns: UInt64
    var timer_fires: Int

    def __init__(out self, start_ns: UInt64 = 1_000_000):
        self.wheel = TimingWheel(start_ns)
        self.now_ns = start_ns
        self.timer_fires = 0


def _h_push_lifo(
    shard: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
):
    pass


def _h_push_fifo(
    shard: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
):
    pass


def _h_sched_timer(
    shard: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    node: MutPointer[TimerNode, MutUnsafeUntrackedOrigin],
    delay_ns: UInt64,
):
    var h = shard.unsafe_bitcast[_SimHarness]()
    if case .some(hdr) = node[].header:
        h[].wheel.insert(node, hdr, delay_ns, h[].now_ns)


def _h_cancel_timer(
    shard: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    node: MutPointer[TimerNode, MutUnsafeUntrackedOrigin],
):
    var h = shard.unsafe_bitcast[_SimHarness]()
    h[].wheel.cancel(node)


def _make_sim_worker(mut h: _SimHarness) -> WorkerHandle:
    return WorkerHandle(
        shard_ptr=Pointer(to=h)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        now_ns_ptr=Pointer(to=h.now_ns).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ](),
        shard_id=UInt16(0),
        inline_depth=UInt8(0),
        in_block_on=False,
        push_lifo_fn=_h_push_lifo,
        push_fifo_fn=_h_push_fifo,
        schedule_timer_fn=_h_sched_timer,
        cancel_timer_fn=_h_cancel_timer,
    )


def _slab_op_cleanup(
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
):
    var slab = ctx.unsafe_bitcast[StatsSlabAllocator]()
    slab[].free(op.unsafe_bitcast[NoneType]())


def _timer_cb(
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    guard case .some(sp) = worker.shard_ptr else:
        return
    var h = sp.unsafe_bitcast[_SimHarness]()
    h[].timer_fires += 1
    op[].state = OpStateCode.DONE


@always_inline
def _mix_digest(acc: UInt64, val: UInt64) -> UInt64:
    var x = acc ^ (val + UInt64(0x9E3779B97F4A7C15))
    x = (x ^ (x >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * UInt64(0x94D049BB133111EB)
    return x ^ (x >> 31)


def _init_hdr() -> IntrusiveOpHeader:
    return IntrusiveOpHeader()


def _run_seeded_scenario(
    seed: UInt64,
    mut slab: StatsSlabAllocator,
) raises -> UInt64:
    var cfg = SimFaultConfig(
        short_io_pct=UInt8(35),
        reorder_pct=UInt8(25),
        enobufs_pct=UInt8(15),
        delayed_notif_pct=UInt8(40),
        cancel_race_pct=UInt8(30),
        buf_inc_pct=UInt8(25),
        min_delay_ns=UInt64(500),
        max_delay_ns=UInt64(50_000),
    )
    var sim = SimProactor(seed, cfg)
    var pair = sim.create_socket_pair()
    var fd_a = pair[0]
    var fd_b = pair[1]
    var harness = _SimHarness(UInt64(1_000_000))
    var worker = _make_sim_worker(harness)
    var quarantine = CancelQuarantine()
    var digest = UInt64(0x517CC1B727220A95) ^ seed

    var slab_ctx = MutOpaquePointer[MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(Pointer(to=slab))
    )

    var scenario_kind = Int(seed % UInt64(5))

    if scenario_kind == 0:
        # Scenario 0: SEND_ZC (with delayed CQE_F_NOTIF) + short write + ENOBUFS
        var tx_opt = slab.alloc_bytes(4096)
        guard case .some(tx_raw) = tx_opt else:
            raise Error("slab alloc failed in DST scenario 0")
        var tx_ptr = tx_raw.unsafe_bitcast[UInt8]()
        for i in range(64):
            tx_ptr[unsafe_offset=i] = UInt8((Int(seed) + i) & 0xFF)

        var op = InFlightOp[MutUnsafeUntrackedOrigin, SimProactor](
            tx_ptr, 3584, fd_a, OpKind.SEND_ZC
        )
        sim.submit_send(
            op.header_ptr(),
            fd_a,
            ImmPointer[UInt8, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(tx_ptr)
            ),
            3584,
            worker,
        )
        try:
            var sent = op^.await_complete(sim, worker)
            digest = _mix_digest(digest, UInt64(sent))
        except err:
            digest = _mix_digest(digest, UInt64(Int(err.code) & 0xFFFF_FFFF))
        slab.free(tx_raw)

    elif scenario_kind == 1:
        # Scenario 1: Raced ASYNC_CANCEL on InFlightOp (may complete, cancel, or WAIT_NOTIF -> NOTIF)
        var tx_opt = slab.alloc_bytes(4096)
        guard case .some(tx_raw) = tx_opt else:
            raise Error("slab alloc failed in DST scenario 1")
        var tx_ptr = tx_raw.unsafe_bitcast[UInt8]()
        var op = InFlightOp[MutUnsafeUntrackedOrigin, SimProactor](
            tx_ptr, 3584, fd_a, OpKind.SEND_ZC
        )
        sim.submit_send(
            op.header_ptr(),
            fd_a,
            ImmPointer[UInt8, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(tx_ptr)
            ),
            3584,
            worker,
        )
        if (seed & UInt64(8)) != 0:
            _ = sim.poll_and_wait(Optional(UInt64(10_000)), worker)
        var cancel_res = op^.cancel_and_drain(sim, worker)
        if case .some(v) = cancel_res:
            digest = _mix_digest(digest, UInt64(v & 0xFFFF_FFFF))
        else:
            digest = _mix_digest(digest, UInt64(0xCAFE))
        slab.free(tx_raw)

    elif scenario_kind == 2:
        # Scenario 2: Slab-backed OwnedInFlightOp cancelled into CancelQuarantine
        var owned_opt = slab.alloc_bytes(128)
        guard case .some(owned_mem) = owned_opt else:
            raise Error("slab alloc header failed in DST scenario 2")
        var buf_opt = slab.alloc_bytes(512)
        guard case .some(buf_mem) = buf_opt else:
            slab.free(owned_mem)
            raise Error("slab alloc buf failed in DST scenario 2")

        var hdr_ptr = owned_mem.unsafe_bitcast[IntrusiveOpHeader]()
        var buf_ptr = buf_mem.unsafe_bitcast[UInt8]()

        var seed_byte = UInt8(seed & 0xFF)
        sim.push_rx_bytes(fd_b, Pointer(to=seed_byte), 1)

        var owned = OwnedInFlightOp[SimProactor](
            hdr_ptr, buf_ptr, 512, fd_b, OpKind.RECV
        )
        sim.submit_recv(owned.header_ptr(), fd_b, buf_ptr, 512, worker)
        if (seed & UInt64(16)) != 0:
            _ = sim.poll_and_wait(Optional(UInt64(10_000)), worker)

        owned^.cancel_to_quarantine(sim, quarantine, _slab_op_cleanup, slab_ctx)
        while not quarantine.is_empty():
            _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), worker)
            _ = quarantine.reap()
        slab.free(buf_mem)
        digest = _mix_digest(digest, UInt64(0x2222))

    elif scenario_kind == 3:
        # Scenario 3: Buffered recv + BufLease lifecycle + IOU_PBUF_RING_INC + reordering
        var hdr_opt = slab.alloc_bytes(64)
        guard case .some(hdr_mem) = hdr_opt else:
            raise Error("slab alloc failed in DST scenario 3")
        var hdr_ptr = hdr_mem.unsafe_bitcast[IntrusiveOpHeader]()
        hdr_ptr.unsafe_write(init_with=_init_hdr)

        var seed_payload = UInt8((seed >> 3) & 0xFF)
        sim.push_rx_bytes(fd_b, Pointer(to=seed_payload), 1)
        sim.submit_recv_buffered(hdr_ptr, fd_b, UInt16(0), worker)
        while hdr_ptr[].state != OpStateCode.DONE:
            _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), worker)

        try:
            var lease = sim.take_lease_or_raise(
                UInt16(0), hdr_ptr[].res, hdr_ptr[].flags
            )
            digest = _mix_digest(digest, UInt64(lease.len))
            lease^.release(sim)
        except err:
            digest = _mix_digest(digest, UInt64(Int(err.code) & 0xFFFF_FFFF))
        slab.free(hdr_mem)

    else:
        # Scenario 4: Simulated clock timeout race via TimingWheel + SimProactor
        var t_op_opt = slab.alloc_bytes(64)
        var io_opt = slab.alloc_bytes(64)
        var rx_opt = slab.alloc_bytes(256)
        guard case .some(t_op_mem) = t_op_opt else:
            raise Error("slab alloc t_op failed in DST scenario 4")
        guard case .some(io_mem) = io_opt else:
            slab.free(t_op_mem)
            raise Error("slab alloc io failed in DST scenario 4")
        guard case .some(rx_mem) = rx_opt else:
            slab.free(t_op_mem)
            slab.free(io_mem)
            raise Error("slab alloc rx failed in DST scenario 4")

        var t_op = t_op_mem.unsafe_bitcast[IntrusiveOpHeader]()
        t_op.unsafe_write(init_with=_init_hdr)
        t_op[].complete_fn = _timer_cb

        var node = TimerNode()
        var delay = TICK_NS * UInt64(1 + Int(seed % UInt64(8)))
        harness.wheel.insert(
            Pointer(to=node).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            t_op,
            delay,
            harness.now_ns,
        )

        var io_hdr = io_mem.unsafe_bitcast[IntrusiveOpHeader]()
        io_hdr.unsafe_write(init_with=_init_hdr)
        var s4_byte = UInt8((seed >> 5) & 0xFF)
        sim.push_rx_bytes(fd_a, Pointer(to=s4_byte), 1)
        sim.submit_recv(
            io_hdr, fd_a, rx_mem.unsafe_bitcast[UInt8](), 256, worker
        )

        var delta = TICK_NS * UInt64(10)
        harness.now_ns += delta
        sim.advance_clock(delta)
        _ = harness.wheel.advance(harness.now_ns, worker)
        _ = node
        while io_hdr[].state != OpStateCode.DONE:
            _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), worker)

        digest = _mix_digest(
            digest,
            UInt64(harness.timer_fires) ^ UInt64(Int(io_hdr[].res) & 0xFFFF),
        )
        slab.free(rx_mem)
        slab.free(io_mem)
        slab.free(t_op_mem)

    # Close virtual socket pair so strict_fds invariant verifies zero FD leaks
    sim.close_fd(fd_a)
    sim.close_fd(fd_b)

    # Mandatory per-seed invariants (StatsSlabAllocator ensures local_allocs() > 0!)
    assert_true(
        slab.local_allocs() > 0,
        String(
            t"StatsSlabAllocator blind spot: local_allocs()==0 on seed {seed}"
        ),
    )
    assert_equal(
        slab.local_allocs(),
        slab.local_frees() + slab.remote_reclaimed(),
        String(t"slab leak on DST seed {seed}"),
    )
    sim.assert_invariants(strict_fds=True)
    assert_true(
        quarantine.is_empty(),
        String(t"non-empty CancelQuarantine on DST seed {seed}"),
    )
    return digest


def _parse_dst_seed_env() -> Optional[UInt64]:
    """Parses optional `PERNO_DST_SEED` (decimal or `0x` hex) for single-seed replay (`12.3`).
    """
    var raw = getenv("PERNO_DST_SEED", "")
    if raw.byte_length() == 0:
        return None
    var bytes = raw.as_bytes()
    var n = len(bytes)
    var i = 0
    var base: UInt64 = 10
    if (
        n >= 2
        and bytes[0] == UInt8(ord("0"))
        and (bytes[1] == UInt8(ord("x")) or bytes[1] == UInt8(ord("X")))
    ):
        base = 16
        i = 2
    var acc: UInt64 = 0
    var saw_digit = False
    while i < n:
        var ch = bytes[i]
        var digit: UInt64
        if ch >= UInt8(ord("0")) and ch <= UInt8(ord("9")):
            digit = UInt64(ch - UInt8(ord("0")))
        elif base == 16 and ch >= UInt8(ord("a")) and ch <= UInt8(ord("f")):
            digit = UInt64(10 + ch - UInt8(ord("a")))
        elif base == 16 and ch >= UInt8(ord("A")) and ch <= UInt8(ord("F")):
            digit = UInt64(10 + ch - UInt8(ord("A")))
        else:
            break
        acc = acc * base + digit
        saw_digit = True
        i += 1
    if not saw_digit:
        return None
    return Optional(acc)


def test_dst_10000_plus_fault_injection_seeds() raises:
    var slab = StatsSlabAllocator(UInt16(0))
    var aggregate_digest: UInt64 = 0

    if case .some(replay_seed) = _parse_dst_seed_env():
        var d1 = _run_seeded_scenario(replay_seed, slab)
        var d2 = _run_seeded_scenario(replay_seed, slab)
        assert_equal(d1, d2)
        assert_true(slab.local_allocs() > 0)
        assert_equal(
            slab.local_allocs(), slab.local_frees() + slab.remote_reclaimed()
        )
        return

    for i in range(NUM_DST_SEEDS):
        var seed = UInt64(0x1000 + i)
        var d = _run_seeded_scenario(seed, slab)
        aggregate_digest = _mix_digest(aggregate_digest, d)

    assert_true(slab.local_allocs() >= NUM_DST_SEEDS)
    assert_equal(
        slab.local_allocs(), slab.local_frees() + slab.remote_reclaimed()
    )
    assert_true(aggregate_digest != 0)


def test_dst_bit_exact_seed_replay() raises:
    var slab_a = StatsSlabAllocator(UInt16(0))
    var slab_b = StatsSlabAllocator(UInt16(0))

    for i in range(500):
        var seed = UInt64(0xBEEF_0000 + i * 17)
        var d1 = _run_seeded_scenario(seed, slab_a)
        var d2 = _run_seeded_scenario(seed, slab_b)
        assert_equal(
            d1,
            d2,
            String(t"non-deterministic SimProactor replay on seed {seed}"),
        )

    assert_true(slab_a.local_allocs() >= 500)
    assert_equal(slab_a.local_allocs(), slab_b.local_allocs())
    assert_equal(
        slab_a.local_allocs(), slab_a.local_frees() + slab_a.remote_reclaimed()
    )
    assert_equal(
        slab_b.local_allocs(), slab_b.local_frees() + slab_b.remote_reclaimed()
    )


def _r3_generic_protocol[
    I: Io
](mut io: I, delay: Duration, vpath: String, use_file: Bool) raises -> Int:
    """ONE unmodified generic protocol running on BOTH DefaultProactor AND SimProactor DST.
    """
    var echoed = 0
    with TcpListener.bind(io, SockAddr.localhost(0)).closing(io) as listener:
        var addr = listener[].local_addr()
        var grp = IoGroup.for_io(io)

        # Server fiber runs accept + recv FIRST (exercises parked accept & parked recv on SimProactor!)
        def _server(mut sio: I) raises {var listener, mut echoed}:
            with listener[].accept(sio).closing(sio) as srv:
                var rx = List[UInt8](length=22, fill=UInt8(0))
                srv[].recv_exact(sio, Span(rx))
                echoed = srv[].send_all(sio, Span(rx))

        def _client(mut cio: I) raises {imm addr, imm delay}:
            cio.yield_now()
            with TcpStream.connect(cio, addr).closing(cio) as cli:
                cio.sleep(delay)
                var req = StaticString("PERNO-DST-PROTOCOL-OK!")
                _ = cli[].send_all(cio, req)
                var reply = List[UInt8](length=22, fill=UInt8(0))
                cli[].recv_exact(cio, Span(reply))
                var req_bytes = req.as_bytes()
                for i in range(22):
                    if reply[i] != req_bytes[i]:
                        raise Error("generic protocol echo mismatch")

        grp.spawn(io, _server)
        grp.spawn(io, _client)
        grp^.wait_all_raising(io)

    if use_file:
        with File.create(io, vpath).closing(io) as f:
            var nw = f[].write_all_at(io, 0, "sim-vfs-ok")
            f[].sync_all(io, full_sync=False)
            if nw != 10:
                raise Error("virtual file write_all_at mismatch")
        with File.open_read(io, vpath).closing(io) as f2:
            var rbuf = List[UInt8](length=10, fill=UInt8(0))
            f2[].read_exact_at(io, 0, Span(rbuf))
            if rbuf[0] != UInt8(ord("s")) or rbuf[9] != UInt8(ord("k")):
                raise Error("virtual file read_exact_at mismatch")
    return echoed


def test_r3_ux_04_dual_default_and_sim_proactor_250_sim_secs() raises:
    """R3-UX-04 regression: ONE generic `my_protocol[I: Io]` runs seamlessly on BOTH
    live `DefaultProactor` AND 50 deterministic `SimProactor` seeds (50 x 5s = 250
    simulated seconds) with 60% short-I/O & 30% reorder in < 10 ms real wall time!
    """
    var clock = CalibratedClock()

    # 1. Run on LIVE DefaultProactor (macOS kqueue loopback)
    comptime if CompilationTarget.is_macos():
        var live_shard = CoreShard(shard_id=UInt16(0))
        var live_exec = FiberExecutor(live_shard)

        def _run_live(mut io: FiberIo[]) raises -> Int:
            return _r3_generic_protocol(
                io, Duration.ms(1), String(""), use_file=False
            )

        var live_echoed = live_exec.run_fiber(_run_live)
        assert_equal(live_echoed, 22)
        _ = live_exec^
        _ = live_shard^

    # 2. Run the EXACT SAME generic protocol across 50 deterministic SimProactor seeds
    #    with ProactorConfig.sim_faults (60% short-I/O, 30% reorder) + virtual FS +
    #    5 simulated seconds per seed = 250 SIMULATED SECONDS total!
    var faults = SimFaultConfig(
        short_io_pct=UInt8(60),
        reorder_pct=UInt8(30),
        min_delay_ns=UInt64(500),
        max_delay_ns=UInt64(5_000),
    )
    var t0 = clock.now_ns()
    var total_echoed = 0
    for s in range(50):
        var cfg = ProactorConfig(seed=UInt64(5000 + s), sim_faults=faults)
        var sim_shard = CoreShard[SimProactor](shard_id=UInt16(0), config=cfg)
        var sim_exec = FiberExecutor(sim_shard)

        def _run_sim(mut io: FiberIo[SimProactor]) raises -> Int:
            return _r3_generic_protocol(
                io, Duration.secs(5), String("/sim/proto.dat"), use_file=True
            )

        total_echoed += sim_exec.run_fiber(_run_sim)
        var last_vnow = sim_shard.proactor_ref().virtual_now_ns
        assert_true(last_vnow >= Duration.secs(5).as_ns())
        sim_shard.proactor_ref().assert_invariants(strict_fds=True)
        _ = sim_exec^
        _ = sim_shard^

    var wall_ms = Float64(clock.now_ns() - t0) / 1_000_000.0
    assert_equal(total_echoed, 50 * 22)
    assert_true(
        wall_ms < 100.0,
        String(
            t"250 simulated seconds took {wall_ms} ms real wall time (expected"
            t" < 100 ms)"
        ),
    )


def test_sim_proactor_strict_badf_and_invariants() raises:
    """Gap 12.3: `SimProactor(strict_badf=True)` rejects bogus/closed FDs with `BADF`
    and `verify_invariants(strict_fds=True)` catches open FD leaks."""
    var sim = SimProactor(seed=UInt64(999))
    assert_true(sim.strict_badf)
    var harness = _SimHarness(UInt64(1_000_000))
    var worker = _make_sim_worker(harness)

    var dummy = UInt8(0)
    var dp = Pointer(to=dummy).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var hdr = IntrusiveOpHeader()
    var hp = Pointer(to=hdr).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

    # Bogus FD 777 must return IoError.BADF across recv, recv_buffered, send, accept, file_read, file_write, fsync, close
    sim.submit_recv(hp, Int32(777), dp, 1, worker)
    while hdr.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), worker)
    assert_equal(hdr.res, IoError.BADF.code)

    hdr = IntrusiveOpHeader()
    sim.submit_recv_buffered(hp, Int32(777), UInt16(0), worker)
    while hdr.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), worker)
    assert_equal(hdr.res, IoError.BADF.code)

    hdr = IntrusiveOpHeader()
    sim.submit_send(hp, Int32(777), dp.unsafe_mut_cast[False](), 1, worker)
    while hdr.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), worker)
    assert_equal(hdr.res, IoError.BADF.code)

    hdr = IntrusiveOpHeader()
    sim.submit_accept_multi(hp, Int32(777), worker)
    while hdr.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), worker)
    assert_equal(hdr.res, IoError.BADF.code)

    hdr = IntrusiveOpHeader()
    sim.submit_file_read(hp, Int32(777), dp, 1, Int64(0), worker)
    while hdr.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), worker)
    assert_equal(hdr.res, IoError.BADF.code)

    hdr = IntrusiveOpHeader()
    sim.submit_file_write(
        hp, Int32(777), dp.unsafe_mut_cast[False](), 1, Int64(0), worker
    )
    while hdr.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), worker)
    assert_equal(hdr.res, IoError.BADF.code)

    hdr = IntrusiveOpHeader()
    sim.submit_fsync(hp, Int32(777), True, worker)
    while hdr.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), worker)
    assert_equal(hdr.res, IoError.BADF.code)

    hdr = IntrusiveOpHeader()
    sim.submit_close(hp, Int32(777), worker)
    while hdr.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), worker)
    assert_equal(hdr.res, IoError.BADF.code)

    # verify_invariants(strict_fds=True) detects leaked open virtual FDs
    var pair = sim.create_socket_pair()
    assert_equal(sim.open_fd_count(), 2)
    assert_false(sim.verify_invariants(strict_fds=True))
    assert_true(sim.verify_invariants(strict_fds=False))

    sim.close_fd(pair[0])
    sim.close_fd(pair[1])
    assert_equal(sim.open_fd_count(), 0)
    sim.assert_invariants(strict_fds=True)
    _ = dummy
    _ = hdr


def test_wave3_sim_udp_loss_dup_reorder_and_connected() raises:
    """Gap 6.3 + 2.2: Virtual UDP `send_to`/`recv_from`, connected UDP, loss/dup/reorder faults.
    """
    # 1. Clean virtual UDP round-trip + connected UDP via ProactorIo[SimProactor]
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var pio = ProactorIo(shard)
    var sim = shard.proactor_ptr()

    with UdpSocket.bind(pio, SockAddr.localhost(0)).closing(pio) as srv:
        var srv_addr = srv[].local_addr()
        with UdpSocket.bind(pio, SockAddr.localhost(0)).closing(pio) as cli:
            var cli_addr = cli[].local_addr()
            var n_sent = cli[].send_to(
                pio, StaticString("hello-sim-udp"), srv_addr
            )
            assert_equal(n_sent, 13)
            var rx = Array[UInt8, 32](fill=UInt8(0))
            var got = srv[].recv_from(pio, Span(rx))
            assert_equal(got[0], 13)
            assert_equal(got[1].port(), cli_addr.port())
            assert_equal(rx[0], UInt8(ord("h")))
            assert_equal(rx[12], UInt8(ord("p")))

            # Connected UDP on SimProactor
            cli[].connect(pio, srv_addr)
            assert_equal(cli[].peer_addr(pio).port(), srv_addr.port())
            var n2 = cli[].send(pio, StaticString("conn-dgram"))
            assert_equal(n2, 10)
            var rx2 = Array[UInt8, 32](fill=UInt8(0))
            var n2_rx = srv[].recv(pio, Span(rx2))
            assert_equal(n2_rx, 10)
            assert_equal(rx2[0], UInt8(ord("c")))
            assert_equal(rx2[9], UInt8(ord("m")))
    sim[].assert_invariants(strict_fds=True)
    _ = pio
    _ = shard^

    # 2. Seeded UDP loss + duplication + reorder injection
    var loss_cfg = ProactorConfig(
        seed=UInt64(0xCAFE_1234),
        sim_faults=SimFaultConfig(
            udp_loss_pct=100, min_delay_ns=100, max_delay_ns=500
        ),
    )
    var shard_loss = CoreShard[SimProactor](shard_id=UInt16(0), config=loss_cfg)
    var pio_loss = ProactorIo(shard_loss)
    var sim_loss = shard_loss.proactor_ptr()
    with UdpSocket.bind(pio_loss, SockAddr.localhost(0)).closing(pio_loss) as s:
        with UdpSocket.unbound(pio_loss).closing(pio_loss) as c:
            _ = c[].send_to(pio_loss, StaticString("drop-me"), s[].local_addr())
            assert_equal(sim_loss[]._udp_dropped_count, 1)
            # Timed recv_from must hit TIMED_OUT since datagram was dropped
            var buf = Array[UInt8, 16](fill=UInt8(0))
            var timed_out = False
            try:
                _ = s[].recv_from_timeout(pio_loss, Span(buf), Duration.ms(5))
            except err:
                timed_out = err == IoError.TIMED_OUT
            assert_true(timed_out)
    sim_loss[].assert_invariants(strict_fds=True)
    _ = pio_loss
    _ = shard_loss^

    var dup_cfg = ProactorConfig(
        seed=UInt64(0xBEEF_5678),
        sim_faults=SimFaultConfig(
            udp_dup_pct=100, min_delay_ns=100, max_delay_ns=500
        ),
    )
    var shard_dup = CoreShard[SimProactor](shard_id=UInt16(0), config=dup_cfg)
    var pio_dup = ProactorIo(shard_dup)
    var sim_dup = shard_dup.proactor_ptr()
    with UdpSocket.bind(pio_dup, SockAddr.localhost(0)).closing(pio_dup) as s:
        with UdpSocket.unbound(pio_dup).closing(pio_dup) as c:
            _ = c[].send_to(pio_dup, StaticString("dup!"), s[].local_addr())
            assert_equal(sim_dup[]._udp_duplicated_count, 1)
            var b1 = Array[UInt8, 8](fill=UInt8(0))
            var b2 = Array[UInt8, 8](fill=UInt8(0))
            assert_equal(s[].recv_from(pio_dup, Span(b1))[0], 4)
            assert_equal(s[].recv_from(pio_dup, Span(b2))[0], 4)
            assert_equal(b1[0], UInt8(ord("d")))
            assert_equal(b2[0], UInt8(ord("d")))
    sim_dup[].assert_invariants(strict_fds=True)
    _ = pio_dup
    _ = shard_dup^


def test_wave3_sim_unix_pipe_signals_and_wall_clock() raises:
    """Gap 6.3: Virtual `AF_UNIX`, virtual pipes, virtual signals, and virtual `WallClock` NTP jumps.
    """
    var sim = SimProactor(seed=UInt64(0x7777))
    var harness = _SimHarness(UInt64(1_000_000))
    var worker = _make_sim_worker(harness)

    # 1. Virtual AF_UNIX bind -> connect -> accept -> send/recv
    var lfd = sim.virtual_unix_bind(String("/sim/app.sock"))
    var cfd = sim.virtual_unix_connect(String("/sim/app.sock"))
    var acc_hdr = IntrusiveOpHeader()
    var acc_hp = Pointer(to=acc_hdr).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    sim.submit_accept_multi(acc_hp, lfd, worker)
    while acc_hdr.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), worker)
    assert_true(acc_hdr.res >= 0)
    var sfd = acc_hdr.res

    var tx = Array[UInt8, 6](fill=UInt8(0x41))
    var rx = Array[UInt8, 6](fill=UInt8(0))
    var sh = IntrusiveOpHeader()
    var rh = IntrusiveOpHeader()
    var shp = Pointer(to=sh).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var rhp = Pointer(to=rh).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    sim.submit_send(
        shp,
        cfd,
        tx.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        6,
        worker,
    )
    sim.submit_recv(
        rhp,
        sfd,
        rx.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        6,
        worker,
    )
    while sh.state != OpStateCode.DONE or rh.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), worker)
    assert_equal(sh.res, Int32(6))
    assert_equal(rh.res, Int32(6))
    assert_equal(rx[0], UInt8(0x41))
    sim.close_fd(cfd)
    sim.close_fd(sfd)
    sim.close_fd(lfd)

    # 2. Virtual pipe pair + submit_pipe_write / submit_pipe_read
    var pipe_pair = sim.virtual_pipe_pair()
    var rfd = pipe_pair[0]
    var wfd = pipe_pair[1]
    var ptx = Array[UInt8, 4](fill=UInt8(0x5A))
    var prx = Array[UInt8, 4](fill=UInt8(0))
    sh = IntrusiveOpHeader()
    rh = IntrusiveOpHeader()
    sim.submit_pipe_write(
        shp,
        wfd,
        ptx.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        4,
        worker,
    )
    sim.submit_pipe_read(
        rhp,
        rfd,
        prx.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        4,
        worker,
    )
    while sh.state != OpStateCode.DONE or rh.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), worker)
    assert_equal(sh.res, Int32(4))
    assert_equal(rh.res, Int32(4))
    assert_equal(prx[3], UInt8(0x5A))
    sim.close_fd(wfd)
    sim.close_fd(rfd)

    # 3. Virtual signals (FIFO inject/pop)
    assert_equal(sim.pending_signal_count(), 0)
    sim.inject_signal(Int32(2))  # SIGINT
    sim.inject_signal(Int32(15))  # SIGTERM
    assert_equal(sim.pending_signal_count(), 2)
    assert_true(sim.has_pending_signal(Int32(15)))
    assert_equal(sim.pop_signal().value(), Int32(2))
    assert_equal(sim.pop_signal().value(), Int32(15))
    assert_false(Bool(sim.pop_signal()))

    # 4. Virtual WallClock skew & backward NTP jump (monotonic clock never regresses!)
    var mono_before = sim.virtual_now_ns
    var wall_before = sim.wall_now_ns()
    sim.advance_wall_clock_jump(Int64(-5_000_000_000))  # -5s backward NTP step
    assert_equal(sim.virtual_now_ns, mono_before)
    assert_equal(sim.wall_now_ns(), wall_before - Int64(5_000_000_000))
    sim.set_wall_clock_skew_ns(Int64(10_000_000_000))  # +10s forward skew
    assert_equal(
        sim.wall_now_ns(),
        sim.wall_clock_base_ns + Int64(mono_before) + Int64(10_000_000_000),
    )

    sim.assert_invariants(strict_fds=True)
    _ = tx
    _ = rx
    _ = ptx
    _ = prx
    _ = acc_hdr
    _ = sh
    _ = rh


def test_wave3_sim_network_chaos_and_crash_storage() raises:
    """Gap 12.2: Partitions/blackholes, bounded `rx_buf_cap` backpressure, tail spikes,
    `ENOSPC`/`EIO`, and crash-consistent `durable_data` vs `dirty_data` power loss.
    """
    # 1. Directional partition + heal + bounded rx_buf_cap backpressure + bimodal tail spikes
    var faults = SimFaultConfig(
        min_delay_ns=1_000,
        max_delay_ns=2_000,
        tail_spike_pct=100,
        tail_spike_max_ns=10_000_000,
    )
    var sim = SimProactor(UInt64(0x4242), faults)
    var harness = _SimHarness(UInt64(0))
    var worker = _make_sim_worker(harness)

    var pair = sim.create_socket_pair()
    var a = pair[0]
    var b = pair[1]

    # Partition a -> b: send completes locally but b receives nothing until healed
    sim.partition_fd(a, b, bidirectional=False)
    assert_true(sim.is_partitioned(a, b))
    assert_false(sim.is_partitioned(b, a))

    var tx = Array[UInt8, 8](fill=UInt8(0x33))
    var rx = Array[UInt8, 8](fill=UInt8(0))
    var sh = IntrusiveOpHeader()
    var rh = IntrusiveOpHeader()
    var shp = Pointer(to=sh).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var rhp = Pointer(to=rh).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

    sim.submit_send(
        shp,
        a,
        tx.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        8,
        worker,
    )
    while sh.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(50_000_000)), worker)
    assert_equal(sh.res, Int32(8))
    assert_true(sim._tail_spike_count >= 1)

    # b's recv must park since a->b was partitioned; cancel it cleanly
    sim.submit_recv(
        rhp,
        b,
        rx.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        8,
        worker,
    )
    _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), worker)
    assert_true(rh.state != OpStateCode.DONE)
    sim.submit_cancel(rhp)
    while rh.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), worker)
    assert_equal(rh.res, IoError.CANCELED.code)

    # Heal partition & test bounded rx_buf_cap (4 bytes): 2nd send parks until b reads!
    sim.heal_partition(a, b, bidirectional=False)
    sim.set_rx_buf_cap(b, 4)

    sh = IntrusiveOpHeader()
    sim.submit_send(
        shp,
        a,
        tx.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        8,
        worker,
    )
    while sh.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(50_000_000)), worker)
    # Clamped to 4-byte receive window!
    assert_equal(sh.res, Int32(4))

    # Next send must park in send_waiters because b's rx_buf is full (4/4)
    var sh2 = IntrusiveOpHeader()
    var shp2 = Pointer(to=sh2).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    sim.submit_send(
        shp2,
        a,
        tx.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        4,
        worker,
    )
    _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), worker)
    assert_true(sh2.state != OpStateCode.DONE)

    # Once b drains 4 bytes, parked sender wakes and completes with 4 bytes!
    rh = IntrusiveOpHeader()
    sim.submit_recv(
        rhp,
        b,
        rx.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        4,
        worker,
    )
    while rh.state != OpStateCode.DONE or sh2.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(50_000_000)), worker)
    assert_equal(rh.res, Int32(4))
    assert_equal(sh2.res, Int32(4))
    sim.close_fd(a)
    sim.close_fd(b)

    # 2. Crash-consistent storage: durable_data survives power loss, dirty_data is lost!
    var ffd = sim.virtual_file_open(String("/sim/wal.log"), O_CREAT | O_RDWR)
    var w1: Array[UInt8, 4] = [UInt8(1), UInt8(2), UInt8(3), UInt8(4)]
    var w2: Array[UInt8, 4] = [UInt8(9), UInt8(8), UInt8(7), UInt8(6)]
    var fw = IntrusiveOpHeader()
    var fwp = Pointer(to=fw).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    sim.submit_file_write(
        fwp,
        ffd,
        w1.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        4,
        Int64(0),
        worker,
    )
    while fw.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(50_000_000)), worker)
    assert_true(sim.is_file_dirty(ffd))
    assert_equal(sim.file_size(ffd), 4)
    assert_equal(sim.durable_file_size(ffd), 0)

    # fsync commits w1 -> durable_data
    fw = IntrusiveOpHeader()
    sim.submit_fsync(fwp, ffd, True, worker)
    while fw.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(50_000_000)), worker)
    assert_false(sim.is_file_dirty(ffd))
    assert_equal(sim.durable_file_size(ffd), 4)

    # Write w2 at offset 4 WITHOUT fsync, then cut power (clean rollback mode)!
    fw = IntrusiveOpHeader()
    sim.submit_file_write(
        fwp,
        ffd,
        w2.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        4,
        Int64(4),
        worker,
    )
    while fw.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(50_000_000)), worker)
    assert_equal(sim.file_size(ffd), 8)
    assert_true(sim.is_file_dirty(ffd))

    var lost_files = sim.crash_and_recover(tear_sectors=False)
    assert_equal(lost_files, 1)
    assert_equal(sim.open_fd_count(), 0)

    # Reopen WAL after reboot: w1 survived, un-fsynced w2 vanished!
    var ffd2 = sim.virtual_file_open(String("/sim/wal.log"), O_RDWR)
    assert_equal(sim.file_size(ffd2), 4)
    var rbuf = Array[UInt8, 8](fill=UInt8(0))
    fw = IntrusiveOpHeader()
    sim.submit_file_read(
        fwp,
        ffd2,
        rbuf.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        8,
        Int64(0),
        worker,
    )
    while fw.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(50_000_000)), worker)
    assert_equal(fw.res, Int32(4))
    assert_equal(rbuf[0], UInt8(1))
    assert_equal(rbuf[3], UInt8(4))
    sim.close_fd(ffd2)
    sim.assert_invariants(strict_fds=True)

    # 3. ENOSPC & EIO injection
    var disk_faults = SimFaultConfig(enospc_pct=100)
    var sim_nospc = SimProactor(UInt64(0x9999), disk_faults)
    var fd_d = sim_nospc.create_file(0)
    fw = IntrusiveOpHeader()
    sim_nospc.submit_file_write(
        fwp,
        fd_d,
        w1.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        4,
        Int64(0),
        worker,
    )
    while fw.state != OpStateCode.DONE:
        _ = sim_nospc.poll_and_wait(Optional(UInt64(1_000_000)), worker)
    assert_equal(fw.res, SIM_ERR_NOSPC.code)
    sim_nospc.close_fd(fd_d)
    sim_nospc.assert_invariants(strict_fds=True)

    _ = tx
    _ = rx
    _ = w1
    _ = w2
    _ = rbuf
    _ = sh
    _ = sh2
    _ = rh
    _ = fw


def test_wave3_sim_world_swarm_flight_and_shrinker() raises:
    """Gap 12.1 + 12.3: Multi-node single-threaded `SimWorld`, `SimFaultConfig.swarm`,
    `SimFlightRecorder` reproducer, and `shrink_fault_sequence` / `shrink_fault_mask`.
    """
    # 1. Multi-node SimWorld (3 nodes, 1 OS thread, cross-node routing & partitions)
    var world_faults = SimFaultConfig(
        min_delay_ns=500, max_delay_ns=2_000, sched_shuffle_pct=50
    )
    var world = SimCluster(3, seed=UInt64(0x11223344), faults=world_faults)
    assert_equal(world.node_count(), 3)
    var harness = _SimHarness(UInt64(0))
    var worker = _make_sim_worker(harness)

    var n1_udp = world.node_ptr(1)[].virtual_udp_bind(UInt16(5001))
    var n2_udp = world.node_ptr(2)[].virtual_udp_bind(UInt16(5002))

    # Partition node 0 -> node 2; allow node 0 -> node 1
    world.partition_nodes(0, 2, bidirectional=False)
    var msg_a = StaticString("ping-node1")
    var msg_b = StaticString("blocked-node2")
    assert_true(
        world.send_cross_node(
            0, 1, n1_udp, msg_a.as_bytes(), is_dgram=True, src_port=UInt16(4000)
        )
    )
    assert_false(
        world.send_cross_node(
            0, 2, n2_udp, msg_b.as_bytes(), is_dgram=True, src_port=UInt16(4000)
        )
    )
    assert_equal(world.cross_node_dropped, 1)

    # Park recv on node 1 and step world until idle
    var rx1 = Array[UInt8, 32](fill=UInt8(0))
    var rh1 = IntrusiveOpHeader()
    var rhp1 = Pointer(to=rh1).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    world.node_ptr(1)[].submit_recv(
        rhp1,
        n1_udp,
        rx1.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        32,
        worker,
    )
    _ = world.run_until_idle(worker)
    assert_equal(rh1.state, OpStateCode.DONE)
    assert_equal(rh1.res, Int32(10))
    assert_equal(rx1[0], UInt8(ord("p")))
    assert_equal(world.cross_node_delivered, 1)

    # Heal 0 -> 2 and deliver message to node 2
    world.heal_nodes(0, 2, bidirectional=False)
    assert_true(
        world.send_cross_node(
            0, 2, n2_udp, msg_b.as_bytes(), is_dgram=True, src_port=UInt16(4000)
        )
    )
    var rx2 = Array[UInt8, 32](fill=UInt8(0))
    var rh2 = IntrusiveOpHeader()
    var rhp2 = Pointer(to=rh2).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    world.node_ptr(2)[].submit_recv(
        rhp2,
        n2_udp,
        rx2.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        32,
        worker,
    )
    _ = world.run_until_idle(worker)
    assert_equal(rh2.res, Int32(13))
    assert_equal(rx2[0], UInt8(ord("b")))
    assert_equal(world.cross_node_delivered, 2)

    world.node_ptr(1)[].close_fd(n1_udp)
    world.node_ptr(2)[].close_fd(n2_udp)
    world.assert_all_invariants(strict_fds=True)

    # 2. SimFaultConfig.swarm(seed) determinism & SimFlightRecorder reproducer
    var sw1 = SimFaultConfig.swarm(UInt64(0xABCD_1234))
    var sw2 = SimFaultConfig.swarm(UInt64(0xABCD_1234))
    assert_equal(sw1.fault_mask, sw2.fault_mask)
    assert_true(sw1.fault_mask != 0)
    assert_equal(sw1.short_io_pct, sw2.short_io_pct)
    assert_equal(sw1.udp_loss_pct, sw2.udp_loss_pct)

    var sim_rec = SimProactor(UInt64(0xABCD_1234), sw1)
    sim_rec.inject_signal(Int32(2))
    sim_rec.advance_wall_clock_jump(Int64(1_000_000))
    var repro = sim_rec.format_reproducer()
    assert_true(repro.byte_length() > 20)
    assert_true(sim_rec.flight.total_recorded() >= 2)
    _ = read_dst_seed(UInt64(123))
    _ = read_dst_fault_mask(FAULT_ALL)

    # 3. Delta-debugging shrinker: shrinks 20-event trace to exact 2-event minimal trigger [7, 13]
    var trace = List[UInt32]()
    for i in range(20):
        trace.append(UInt32(i))

    def _bug_pred(seq: Span[UInt32, _]) -> Bool:
        var saw7 = False
        for i in range(len(seq)):
            if seq[i] == UInt32(7):
                saw7 = True
            elif seq[i] == UInt32(13) and saw7:
                return True
        return False

    var minimal = shrink_fault_sequence(trace, _bug_pred)
    assert_equal(len(minimal), 2)
    assert_equal(minimal[0], UInt32(7))
    assert_equal(minimal[1], UInt32(13))

    # Mask shrinker: shrinks FAULT_ALL to exact minimal failing bit (FAULT_ENOBUFS | FAULT_TAIL_SPIKE)
    def _mask_pred(m: UInt32) -> Bool:
        return (m & FAULT_ENOBUFS) != 0 and (m & FAULT_TAIL_SPIKE) != 0

    var min_mask = shrink_fault_mask(FAULT_ALL, _mask_pred)
    assert_equal(min_mask, FAULT_ENOBUFS | FAULT_TAIL_SPIKE)
    _ = rx1
    _ = rx2
    _ = rh1
    _ = rh2


struct _ShardTaskRec(Defaultable, not Movable):
    var header: IntrusiveOpHeader
    var task_id: Int
    var ran_shard: Int
    var ran_time_ns: UInt64
    var trace_ptr: MutPointer[String, MutUnsafeUntrackedOrigin]

    def __init__(out self):
        self.header = IntrusiveOpHeader()
        self.task_id = 0
        self.ran_shard = -1
        self.ran_time_ns = 0
        self.trace_ptr = MutPointer[String, MutUnsafeUntrackedOrigin](
            unsafe_from_address=8
        )

    def __init__(
        out self,
        task_id: Int,
        trace_ptr: MutPointer[String, MutUnsafeUntrackedOrigin],
    ):
        self.header = IntrusiveOpHeader(OpKind.TASK, _sim_shard_task_cb)
        self.task_id = task_id
        self.ran_shard = -1
        self.ran_time_ns = 0
        self.trace_ptr = trace_ptr


def _sim_shard_task_cb(
    hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var rec = hdr.unsafe_bitcast[_ShardTaskRec]()
    rec[].ran_shard = Int(worker.shard_id)
    rec[].ran_time_ns = worker.now_ns()
    rec[].trace_ptr[].write(rec[].task_id, ":")
    hdr[].state = OpStateCode.DONE


def test_sim_shard_world_spsc_mpsc_latency_and_virtual_heartbeat() raises:
    """Gap 12.1: Full `CoreShard[SimProactor]` `SimShardWorld` on 1 OS thread with
    virtual SPSC/MPSC transit latency, virtual `HeartbeatMonitor` ticks, and steal.
    """
    assert_equal(TaskPriority.LATENCY.raw_value(), UInt8(0))
    assert_equal(TaskPriority.BACKGROUND.raw_value(), UInt8(1))

    var cfg = SimShardWorldConfig(
        num_shards=3,
        seed=UInt64(0x1234_5678_9ABC_DEF0),
        faults=SimFaultConfig(min_delay_ns=500, max_delay_ns=2_000),
        spsc_min_delay_ns=UInt64(20_000),
        spsc_max_delay_ns=UInt64(20_000),
        mpsc_min_delay_ns=UInt64(50_000),
        mpsc_max_delay_ns=UInt64(50_000),
        heartbeat_interval_ns=UInt64(150_000),
    )
    var world = SimShardWorld(cfg^)
    assert_equal(world.shard_count(), 3)

    var trace = OwnedPointer[String](init_with=lambda () -> String: String())
    var trace_ptr = Pointer(to=trace[]).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    # 1. Virtual SPSC transit latency (20_000 ns): Shard 0 -> peer 0 (Shard 1)
    var spsc_rec = OwnedPointer[_ShardTaskRec](
        init_with=lambda () {imm trace_ptr} -> _ShardTaskRec: _ShardTaskRec(
            1, trace_ptr
        )
    )
    var spsc_hdr = (
        Pointer(to=spsc_rec[])
        .unsafe_bitcast[IntrusiveOpHeader]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    assert_true(world.shard_ptr(0)[].send_to_peer_spsc(0, spsc_hdr))
    assert_equal(world.spsc_sent_count(), 1)
    assert_equal(world.spsc_delivered_count(), 0)
    assert_equal(world.pending_envelope_count(), 1)

    _ = world.step(UInt64(10_000))
    assert_equal(world.spsc_delivered_count(), 0)
    assert_true(spsc_rec[].header.state != OpStateCode.DONE)

    _ = world.step(UInt64(10_000))
    assert_equal(world.spsc_delivered_count(), 1)
    assert_equal(spsc_rec[].header.state, OpStateCode.DONE)
    assert_equal(spsc_rec[].ran_shard, 1)
    assert_true(spsc_rec[].ran_time_ns >= UInt64(20_000))

    # 2. Virtual MPSC transit latency (50_000 ns) -> Shard 2 at t = 20_000 + 50_000 = 70_000
    var mpsc_rec = OwnedPointer[_ShardTaskRec](
        init_with=lambda () {imm trace_ptr} -> _ShardTaskRec: _ShardTaskRec(
            2, trace_ptr
        )
    )
    var mpsc_hdr = (
        Pointer(to=mpsc_rec[])
        .unsafe_bitcast[IntrusiveOpHeader]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    assert_true(world.send_mpsc(2, mpsc_hdr))
    assert_equal(world.mpsc_sent_count(), 1)
    assert_equal(world.mpsc_delivered_count(), 0)

    _ = world.step(UInt64(30_000))  # global_now_ns == 50_000
    assert_equal(world.mpsc_delivered_count(), 0)
    assert_true(mpsc_rec[].header.state != OpStateCode.DONE)

    _ = world.step(UInt64(20_000))  # global_now_ns == 70_000
    assert_equal(world.mpsc_delivered_count(), 1)
    assert_equal(mpsc_rec[].header.state, OpStateCode.DONE)
    assert_equal(mpsc_rec[].ran_shard, 2)
    assert_true(mpsc_rec[].ran_time_ns >= UInt64(70_000))

    # 3. Deterministic virtual HeartbeatMonitor ticks & ComputeWorkerSlot promotion
    assert_equal(world.virtual_heartbeat_ticks, 0)
    _ = world.step(
        UInt64(80_000)
    )  # global_now_ns == 150_000 -> crosses 150_000 ns
    assert_equal(world.virtual_heartbeat_ticks, 1)
    assert_equal(
        world.shard_ptr(0)[].heartbeat_ptr()[].load[ordering=.acquire](),
        UInt8(1),
    )

    var ctx = world.shard_ptr(0)[].make_compute_ctx()

    def _left(mut c: ComputeCtx) -> Int:
        return 19

    def _right(mut c: ComputeCtx) -> Int:
        return 23

    var pair_res = ctx.join_pure(_left, _right)
    assert_equal(pair_res[0] + pair_res[1], 42)
    assert_true(ctx.promoted_count() >= 1)

    # 4. Cross-shard push_send stealable task executed deterministically on 1 OS thread
    var steal_rec = OwnedPointer[_ShardTaskRec](
        init_with=lambda () {imm trace_ptr} -> _ShardTaskRec: _ShardTaskRec(
            3, trace_ptr
        )
    )
    world.shard_ptr(0)[].push_send(
        Pointer(to=steal_rec[])
        .unsafe_bitcast[IntrusiveOpHeader]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _ = world.run_until_idle()
    assert_equal(steal_rec[].header.state, OpStateCode.DONE)
    assert_true(trace[].byte_length() > 0)
    world.assert_all_invariants(strict_fds=True)

    _ = spsc_rec^
    _ = mpsc_rec^
    _ = steal_rec^
    _ = trace^


def _run_sim_shard_world_trace(seed: UInt64) raises -> Tuple[UInt64, String]:
    var cfg = SimShardWorldConfig(
        num_shards=3,
        seed=seed,
        faults=SimFaultConfig(
            min_delay_ns=UInt64(500),
            max_delay_ns=UInt64(5_000),
            sched_shuffle_pct=UInt8(90),
        ),
        spsc_min_delay_ns=UInt64(1_000),
        spsc_max_delay_ns=UInt64(8_000),
        mpsc_min_delay_ns=UInt64(1_000),
        mpsc_max_delay_ns=UInt64(8_000),
        heartbeat_interval_ns=UInt64(50_000),
    )
    var world = SimShardWorld(cfg^)
    var trace = OwnedPointer[String](init_with=lambda () -> String: String())
    var trace_ptr = Pointer(to=trace[]).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    var recs = List[OwnedPointer[_ShardTaskRec]](capacity=18)
    for i in range(18):
        var tid = i

        def _mk_rec() {imm tid, imm trace_ptr} -> _ShardTaskRec:
            return _ShardTaskRec(tid, trace_ptr)

        recs.append(OwnedPointer[_ShardTaskRec](init_with=_mk_rec))

    # Enqueue 12 local tasks on Shard 0 (10 FIFO + 2 LIFO) to exercise ready-queue shuffle
    for i in range(10):
        world.shard_ptr(0)[].push_fifo(
            Pointer(to=recs[i][])
            .unsafe_bitcast[IntrusiveOpHeader]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
    world.shard_ptr(0)[].push_lifo(
        Pointer(to=recs[10][])
        .unsafe_bitcast[IntrusiveOpHeader]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    world.shard_ptr(0)[].push_lifo(
        Pointer(to=recs[11][])
        .unsafe_bitcast[IntrusiveOpHeader]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )

    # Enqueue 6 delayed cross-shard SPSC / MPSC tasks across shards
    for i in range(12, 18):
        var hdr_p = (
            Pointer(to=recs[i][])
            .unsafe_bitcast[IntrusiveOpHeader]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        if (i & 1) == 0:
            assert_true(world.send_spsc(i % 3, (i + 1) % 3, hdr_p))
        else:
            assert_true(world.send_mpsc(i % 3, hdr_p))

    _ = world.run_until_idle()
    for i in range(18):
        assert_equal(recs[i][].header.state, OpStateCode.DONE)
    world.assert_all_invariants(strict_fds=True)
    var dig = world.trace_digest
    var out_trace = trace[].copy()
    _ = recs^
    _ = trace^
    return (dig, out_trace^)


def test_sim_shard_world_seed_determinism_and_divergence() raises:
    """Gap 12.1: Identical seeds yield bit-identical traces; distinct seeds diverge.
    """
    var r1 = _run_sim_shard_world_trace(UInt64(0xCAFE_1001))
    var r2 = _run_sim_shard_world_trace(UInt64(0xCAFE_1001))
    assert_equal(r1[0], r2[0])
    assert_equal(r1[1], r2[1])

    var saw_diff_trace = False
    var saw_diff_digest = False
    for s in range(1, 16):
        var rn = _run_sim_shard_world_trace(UInt64(0xCAFE_1001 + s))
        if rn[0] != r1[0]:
            saw_diff_digest = True
        if rn[1] != r1[1]:
            saw_diff_trace = True
    assert_true(saw_diff_digest)
    assert_true(saw_diff_trace)


def test_dst_sim_virtual_dns_records_ttl_nxdomain_delay_and_failover() raises:
    """Gap 6.3: Virtual DNS records, TTL expiry, NXDOMAIN fault injection, lookup delay, and multi-record connect_host failover.
    """
    # 1. Custom records, localhost default, family filter, TTL expiry, remove/clear
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var pio = ProactorIo(shard)
    var sim = shard.proactor_ptr()

    var lo_all = resolve_host(pio, "localhost", UInt16(8080), Int32(AF_UNSPEC))
    assert_equal(len(lo_all), 2)
    assert_equal(lo_all[0], SockAddr.loopback(8080))
    assert_equal(lo_all[1], SockAddr.ipv6_loopback(8080))

    var lo_v4 = resolve_host(pio, "localhost", UInt16(8080), Int32(AF_INET))
    assert_equal(len(lo_v4), 1)
    assert_equal(lo_v4[0], SockAddr.loopback(8080))

    var lo_v6 = resolve_host(pio, "localhost", UInt16(8080), Int32(AF_INET6))
    assert_equal(len(lo_v6), 1)
    assert_equal(lo_v6[0], SockAddr.ipv6_loopback(8080))

    var missing_err = False
    try:
        _ = resolve_host(pio, "unknown.sim", UInt16(80))
    except err:
        missing_err = err == IoError.NOENT
    assert_true(missing_err)

    var multi: List[String] = ["10.1.2.3", "10.1.2.4"]
    sim[].add_dns_record("api.sim", multi, ttl_ns=UInt64(5_000_000))
    var api_addrs = resolve_host(pio, "api.sim", UInt16(443))
    assert_equal(len(api_addrs), 2)
    assert_equal(
        api_addrs[0], SockAddr.from_ipv4_octets(10, 1, 2, 3, UInt16(443))
    )
    assert_equal(
        api_addrs[1], SockAddr.from_ipv4_octets(10, 1, 2, 4, UInt16(443))
    )

    # Advance virtual clock past 5ms TTL -> record expires -> NOENT
    pio.io_sleep_ns(UInt64(6_000_000))
    var expired_err = False
    try:
        _ = resolve_host(pio, "api.sim", UInt16(443))
    except err:
        expired_err = err == IoError.NOENT
    assert_true(expired_err)

    # Record-level default port + explicit port override + remove_dns_record
    sim[].add_dns_record("svc.sim", "10.9.9.1", port=UInt16(7070), ttl_ns=0)
    var svc_def = resolve_host(pio, "svc.sim", UInt16(0))
    assert_equal(
        svc_def[0], SockAddr.from_ipv4_octets(10, 9, 9, 1, UInt16(7070))
    )
    var svc_ov = resolve_host(pio, "svc.sim", UInt16(9090))
    assert_equal(
        svc_ov[0], SockAddr.from_ipv4_octets(10, 9, 9, 1, UInt16(9090))
    )
    assert_true(sim[].remove_dns_record("svc.sim"))
    assert_false(sim[].remove_dns_record("svc.sim"))
    sim[].assert_invariants(strict_fds=True)
    _ = pio
    _ = shard^

    # 2. Simulated lookup delay (dns_delay_ns) & NXDOMAIN fault injection (dns_nxdomain_pct)
    var nx_cfg = ProactorConfig(
        seed=UInt64(0x6301),
        sim_faults=SimFaultConfig(
            dns_nxdomain_pct=UInt8(100),
            dns_delay_ns=UInt64(2_500_000),
        ),
    )
    var nx_shard = CoreShard[SimProactor](shard_id=UInt16(0), config=nx_cfg)
    var nx_pio = ProactorIo(nx_shard)
    var nx_sim = nx_shard.proactor_ptr()
    nx_sim[].add_dns_record("delayed.sim", "10.2.3.4")

    var t0 = nx_pio.io_now_ns()
    var nx_err = False
    try:
        _ = resolve_host(nx_pio, "delayed.sim", UInt16(80))
    except err:
        nx_err = err == IoError.NOENT
    assert_true(nx_err)
    assert_equal(nx_sim[].dns_lookup_count(), 1)
    assert_equal(nx_sim[].dns_nxdomain_count(), 1)
    assert_equal(nx_pio.io_now_ns() - t0, UInt64(2_500_000))

    # FAULT_DNS mask clearing suppresses NXDOMAIN and delay
    var unmasked = SimFaultConfig(
        dns_nxdomain_pct=UInt8(100), dns_delay_ns=UInt64(1_000_000)
    ).with_mask(UInt32(0))
    assert_equal(unmasked.dns_nxdomain_pct, UInt8(0))
    assert_equal(unmasked.dns_delay_ns, UInt64(0))
    assert_false(unmasked.dns_failover_first_fail)
    nx_sim[].assert_invariants(strict_fds=True)
    _ = nx_pio
    _ = nx_shard^

    # 3. Multi-record connect_host failover when primary IP fails with CONNREFUSED
    var fo_cfg = ProactorConfig(
        seed=UInt64(0x6302),
        sim_faults=SimFaultConfig(
            min_delay_ns=UInt64(500),
            max_delay_ns=UInt64(2_000),
            dns_delay_ns=UInt64(500_000),
            dns_failover_first_fail=True,
        ),
    )
    var fo_shard = CoreShard[SimProactor](shard_id=UInt16(0), config=fo_cfg)
    var fo_exec = FiberExecutor(fo_shard)
    var fo_sim = fo_shard.proactor_ptr()
    var fo_addrs: List[String] = ["10.0.0.1", "127.0.0.1"]
    fo_sim[].add_dns_record("failover.sim", fo_addrs)

    def _failover_test(
        mut io: FiberIo[SimProactor],
    ) raises {imm fo_sim} -> Int:
        var t_start = io.io_now_ns()
        with TcpListener.bind(io, SockAddr.localhost(0)).closing(io) as lst:
            var port = lst[].local_addr().port()
            var echoed = 0
            var grp = IoGroup.for_io(io)

            def _srv(
                mut sio: FiberIo[SimProactor],
            ) raises {var lst, mut echoed}:
                with lst[].accept(sio).closing(sio) as conn:
                    var buf = Array[UInt8, 4](fill=UInt8(0))
                    conn.recv_exact(sio, Span(buf))
                    echoed = conn.send_all(sio, Span(buf))

            def _cli(mut cio: FiberIo[SimProactor]) raises {imm port}:
                cio.yield_now()
                with connect_host(cio, "failover.sim", port).closing(
                    cio
                ) as conn:
                    _ = conn.send_all(cio, StaticString("ping"))
                    var reply = Array[UInt8, 4](fill=UInt8(0))
                    conn.recv_exact(cio, Span(reply))
                    assert_equal(reply[0], UInt8(ord("p")))
                    assert_equal(reply[3], UInt8(ord("g")))

            grp.spawn(io, _srv)
            grp.spawn(io, _cli)
            grp^.wait_all_raising(io)
            assert_true(io.io_now_ns() - t_start >= UInt64(500_000))
            assert_equal(fo_sim[].dns_failover_count(), 1)
            return echoed

    assert_equal(fo_exec.run_fiber(_failover_test), 4)
    fo_sim[].assert_invariants(strict_fds=True)
    _ = fo_exec^
    _ = fo_shard^


def test_p0_5a_close_fd_fails_backpressured_peer_send_waiters() raises:
    """P0-5a: Closing a sender FD with backpressured sends parked in `peer.send_waiters`
    must remove and fail those waiter ops so they never strand or fail `verify_zero_leaks()`
    / `assert_invariants(strict_fds=True)`."""
    var sim = SimProactor(
        UInt64(0x5A01), SimFaultConfig(min_delay_ns=100, max_delay_ns=500)
    )
    var harness = _SimHarness(UInt64(0))
    var worker = _make_sim_worker(harness)

    # 1. Stream pair with bounded rx_buf_cap=4: fill b, park two sends from a (plain + SEND_ZC),
    #    then close local sender fd `a` while `b` is still open and full.
    var pair = sim.create_socket_pair()
    var a = pair[0]
    var b = pair[1]
    sim.set_rx_buf_cap(b, 4)

    var tx: Array[UInt8, 8] = [
        UInt8(10),
        UInt8(11),
        UInt8(12),
        UInt8(13),
        UInt8(14),
        UInt8(15),
        UInt8(16),
        UInt8(17),
    ]
    var tx_ptr = (
        tx.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    )

    # First send fills b's 4-byte window
    var sh0 = IntrusiveOpHeader()
    var shp0 = Pointer(to=sh0).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    sim.submit_send(shp0, a, tx_ptr, 4, worker)
    while sh0.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(50_000_000)), worker)
    assert_equal(sh0.res, Int32(4))

    # Park two backpressured sends from `a` in `b.send_waiters`
    var sh1 = IntrusiveOpHeader()
    var shp1 = Pointer(to=sh1).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    sim.submit_send(shp1, a, tx_ptr, 4, worker)

    var sh2 = IntrusiveOpHeader()
    sh2.op_kind = OpKind.SEND_ZC
    var shp2 = Pointer(to=sh2).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    sim.submit_send(shp2, a, tx_ptr, 4, worker)

    _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), worker)
    assert_true(sh1.state != OpStateCode.DONE)
    assert_true(sh2.state != OpStateCode.DONE)
    assert_equal(sim.pending_count(), 2)

    # Close the sender FD `a`: both parked sends must be removed from `b.send_waiters` and fail!
    sim.close_fd(a)
    while sh1.state != OpStateCode.DONE or sh2.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(50_000_000)), worker)
    assert_equal(sh1.res, IoError.CANCELED.code)
    assert_equal(sh2.res, IoError.CANCELED.code)
    assert_equal(sim.pending_count(), 0)

    # Peer `b` still reads the 4 bytes that arrived before close, then observes EOF
    var rx = Array[UInt8, 8](fill=UInt8(0))
    var rh = IntrusiveOpHeader()
    var rhp = Pointer(to=rh).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    sim.submit_recv(
        rhp,
        b,
        rx.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        8,
        worker,
    )
    while rh.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(50_000_000)), worker)
    assert_equal(rh.res, Int32(4))
    assert_equal(rx[0], UInt8(10))
    assert_equal(rx[3], UInt8(13))

    rh = IntrusiveOpHeader()
    sim.submit_recv(
        rhp,
        b,
        rx.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        8,
        worker,
    )
    while rh.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(50_000_000)), worker)
    assert_equal(rh.res, Int32(0))

    sim.close_fd(b)
    assert_true(sim.verify_zero_leaks())
    sim.assert_invariants(strict_fds=True)

    # 2. Virtual pipe backpressured writer closed via close_fd(wfd)
    var pipe_fds = sim.virtual_pipe_pair()
    var rfd = pipe_fds[0]
    var wfd = pipe_fds[1]
    sim.set_rx_buf_cap(rfd, 4)

    var ph0 = IntrusiveOpHeader()
    var php0 = Pointer(to=ph0).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    sim.submit_pipe_write(php0, wfd, tx_ptr, 4, worker)
    while ph0.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(50_000_000)), worker)
    assert_equal(ph0.res, Int32(4))

    var ph1 = IntrusiveOpHeader()
    var php1 = Pointer(to=ph1).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    sim.submit_pipe_write(php1, wfd, tx_ptr, 4, worker)
    _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), worker)
    assert_true(ph1.state != OpStateCode.DONE)

    sim.close_fd(wfd)
    while ph1.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(50_000_000)), worker)
    assert_equal(ph1.res, IoError.CANCELED.code)
    sim.close_fd(rfd)
    assert_true(sim.verify_zero_leaks())
    sim.assert_invariants(strict_fds=True)

    # 3. shutdown_fd(a, SHUT_WR) also fails parked sends with EPIPE
    var pair2 = sim.create_socket_pair()
    var a2 = pair2[0]
    var b2 = pair2[1]
    sim.set_rx_buf_cap(b2, 4)

    var s20 = IntrusiveOpHeader()
    var s20p = Pointer(to=s20).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    sim.submit_send(s20p, a2, tx_ptr, 4, worker)
    while s20.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(50_000_000)), worker)
    assert_equal(s20.res, Int32(4))

    var s21 = IntrusiveOpHeader()
    var s21p = Pointer(to=s21).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    sim.submit_send(s21p, a2, tx_ptr, 4, worker)
    _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), worker)
    assert_true(s21.state != OpStateCode.DONE)

    sim.virtual_shutdown(a2, Int32(SHUT_WR))
    while s21.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(50_000_000)), worker)
    assert_equal(s21.res, IoError.PIPE.code)
    sim.close_fd(a2)
    sim.close_fd(b2)
    assert_true(sim.verify_zero_leaks())
    sim.assert_invariants(strict_fds=True)

    _ = tx
    _ = rx
    _ = sh0
    _ = sh1
    _ = sh2
    _ = rh
    _ = ph0
    _ = ph1
    _ = s20
    _ = s21


def test_p1_9b_sim_proactor_ipv6_bind_peer_and_pipe_recv_buffered() raises:
    """P1-9b:
    1) `SimProactor` + `ProactorIo[SimProactor]` preserve `AF_INET6` across TCP
       bind/connect/accept (`local_addr().is_ipv6()` & `peer_addr().is_ipv6()`)
       and UDP IPv6 bind/send_to/recv_from.
    2) `SimProactor.submit_recv_buffered` supports virtual pipes (`_SIM_FD_PIPE`)
       for immediate data, parked wakeup, and EOF with zero buffer leaks."""
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var io = ProactorIo(shard)
    var sim = shard.proactor_ptr()

    # 1. Virtual TCP IPv6 bind -> connect -> accept -> local_addr & peer_addr are IPv6!
    with TcpListener.bind(io, SockAddr.ipv6_loopback(0)).closing(io) as l6:
        var laddr6 = l6[].local_addr()
        assert_true(laddr6.is_ipv6())
        assert_true(laddr6.port() != UInt16(0))
        with TcpStream.connect(io, laddr6).closing(io) as cli6:
            with l6[].accept(io).closing(io) as srv6:
                var cli_local = cli6[].local_addr(io)
                var cli_peer = cli6[].peer_addr(io)
                var srv_local = srv6[].local_addr(io)
                var srv_peer = srv6[].peer_addr(io)
                assert_true(cli_local.is_ipv6())
                assert_true(cli_peer.is_ipv6())
                assert_true(srv_local.is_ipv6())
                assert_true(srv_peer.is_ipv6())
                assert_equal(cli_peer.port(), laddr6.port())
                assert_equal(srv_local.port(), laddr6.port())
                assert_equal(srv_peer.port(), cli_local.port())

                _ = cli6[].send_all(io, StaticString("v6-hello"))
                var rx6 = Array[UInt8, 8](fill=UInt8(0))
                srv6[].recv_exact(io, Span(rx6))
                assert_equal(rx6[0], UInt8(ord("v")))
                assert_equal(rx6[1], UInt8(ord("6")))
                _ = rx6

    # 2. Virtual UDP IPv6 bind -> send_to -> recv_from returns IPv6 source SockAddr!
    with UdpSocket.bind(io, SockAddr.ipv6_loopback(0)).closing(io) as u_srv:
        var u_srv_addr = u_srv[].local_addr()
        assert_true(u_srv_addr.is_ipv6())
        assert_true(u_srv_addr.port() != UInt16(0))
        with UdpSocket.bind(io, SockAddr.ipv6_loopback(0)).closing(io) as u_cli:
            var u_cli_addr = u_cli[].local_addr()
            assert_true(u_cli_addr.is_ipv6())
            var sent = u_cli[].send_to(
                io, StaticString("udp6-ping").as_bytes(), u_srv_addr
            )
            assert_equal(sent, 9)
            var urx = Array[UInt8, 16](fill=UInt8(0))
            var r_res = u_srv[].recv_from(io, Span(urx))
            assert_equal(r_res[0], 9)
            assert_true(r_res[1].is_ipv6())
            assert_equal(r_res[1].port(), u_cli_addr.port())
            assert_equal(urx[0], UInt8(ord("u")))
            assert_equal(urx[3], UInt8(ord("6")))
            _ = urx

    # 3. SimProactor.submit_recv_buffered on virtual pipe (buffered, parked, and EOF)
    var pipe_fds = sim[].virtual_pipe_pair()
    var rfd = pipe_fds[0]
    var wfd = pipe_fds[1]
    var harness = _SimHarness(UInt64(0))
    var worker = _make_sim_worker(harness)

    # 3a. Data already written -> submit_recv_buffered returns valid BufLease
    var msg1 = StaticString("pipe-buf-1")
    var wh1 = IntrusiveOpHeader()
    var whp1 = Pointer(to=wh1).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    sim[].submit_pipe_write(
        whp1,
        wfd,
        msg1.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        msg1.byte_length(),
        worker,
    )
    while wh1.state != OpStateCode.DONE:
        _ = sim[].poll_and_wait(Optional(UInt64(50_000_000)), worker)
    assert_equal(wh1.res, Int32(10))

    var rh1 = IntrusiveOpHeader()
    var rhp1 = Pointer(to=rh1).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    sim[].submit_recv_buffered(rhp1, rfd, UInt16(0), worker)
    while rh1.state != OpStateCode.DONE:
        _ = sim[].poll_and_wait(Optional(UInt64(50_000_000)), worker)
    assert_equal(rh1.res, Int32(10))
    var lease1 = sim[].take_lease_or_raise(UInt16(0), rh1.res, rh1.flags)
    with lease1^.scope(sim[]) as sp1:
        assert_equal(len(sp1), 10)
        assert_equal(sp1[0], UInt8(ord("p")))
        assert_equal(sp1[9], UInt8(ord("1")))

    # 3b. Parked submit_recv_buffered wakes when submit_pipe_write delivers data
    var rh2 = IntrusiveOpHeader()
    var rhp2 = Pointer(to=rh2).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    sim[].submit_recv_buffered(rhp2, rfd, UInt16(0), worker)
    _ = sim[].poll_and_wait(Optional(UInt64(1_000_000)), worker)
    assert_true(rh2.state != OpStateCode.DONE)

    var msg2 = StaticString("parked!")
    var wh2 = IntrusiveOpHeader()
    var whp2 = Pointer(to=wh2).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    sim[].submit_pipe_write(
        whp2,
        wfd,
        msg2.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        msg2.byte_length(),
        worker,
    )
    while rh2.state != OpStateCode.DONE or wh2.state != OpStateCode.DONE:
        _ = sim[].poll_and_wait(Optional(UInt64(50_000_000)), worker)
    assert_equal(rh2.res, Int32(7))
    var lease2 = sim[].take_lease_or_raise(UInt16(0), rh2.res, rh2.flags)
    with lease2^.scope(sim[]) as sp2:
        assert_equal(len(sp2), 7)
        assert_equal(sp2[0], UInt8(ord("p")))
        assert_equal(sp2[6], UInt8(ord("!")))

    # 3c. Writer closes -> submit_recv_buffered completes with EOF (res == 0, zero leaks)
    sim[].close_fd(wfd)
    var rh3 = IntrusiveOpHeader()
    var rhp3 = Pointer(to=rh3).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    sim[].submit_recv_buffered(rhp3, rfd, UInt16(0), worker)
    while rh3.state != OpStateCode.DONE:
        _ = sim[].poll_and_wait(Optional(UInt64(50_000_000)), worker)
    assert_equal(rh3.res, Int32(0))
    sim[].close_fd(rfd)

    _ = wh1
    _ = wh2
    _ = rh1
    _ = rh2
    _ = rh3
    assert_true(sim[].verify_zero_leaks())
    sim[].assert_invariants(strict_fds=True)
    _ = io
    _ = shard^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
