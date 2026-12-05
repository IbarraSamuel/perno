from std.memory import MutOpaquePointer, MutPointer, Pointer
from std.sys import CompilationTarget
from std.testing import TestSuite, assert_equal, assert_true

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
from perno.io.fs import File
from perno.io.tcp import SockAddr, TcpListener, TcpStream
from perno.io.traits import Io, IoGroup
from perno.mem.arena import CancelQuarantine
from perno.mem.clock import CalibratedClock
from perno.mem.slab import SlabAllocator
from perno.mem.wheel import TICK_NS, TimingWheel
from perno.proactor import DefaultProactor
from perno.proactor.sim import SimFaultConfig, SimProactor
from perno.proactor.traits import ProactorConfig
from perno.sched.worker import CoreShard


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
    shard: MutOpaquePointer[MutUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
):
    pass


def _h_push_fifo(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
):
    pass


def _h_sched_timer(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    node: MutPointer[TimerNode, MutUntrackedOrigin],
    delay_ns: UInt64,
):
    var h = shard.unsafe_bitcast[_SimHarness]()
    if case .some(hdr) = node[].header:
        h[].wheel.insert(node, hdr, delay_ns, h[].now_ns)


def _h_cancel_timer(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    node: MutPointer[TimerNode, MutUntrackedOrigin],
):
    var h = shard.unsafe_bitcast[_SimHarness]()
    h[].wheel.cancel(node)


def _make_sim_worker(mut h: _SimHarness) -> WorkerHandle:
    return WorkerHandle(
        shard_ptr=Pointer(to=h)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        now_ns_ptr=Pointer(to=h.now_ns).unsafe_origin_cast[
            MutUntrackedOrigin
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
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    ctx: MutOpaquePointer[MutUntrackedOrigin],
):
    var slab = ctx.unsafe_bitcast[SlabAllocator[]]()
    slab[].free(op.unsafe_bitcast[NoneType]())


def _timer_cb(
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var h = worker.shard_ptr.unsafe_bitcast[_SimHarness]()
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
    mut slab: SlabAllocator,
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

    var slab_ctx = MutOpaquePointer[MutUntrackedOrigin](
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

        var op = InFlightOp[MutUntrackedOrigin, SimProactor](
            tx_ptr, 3584, fd_a, OpKind.SEND_ZC
        )
        sim.submit_send(
            op.header_ptr(),
            fd_a,
            ImmPointer[UInt8, MutUntrackedOrigin](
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
        var op = InFlightOp[MutUntrackedOrigin, SimProactor](
            tx_ptr, 3584, fd_a, OpKind.SEND_ZC
        )
        sim.submit_send(
            op.header_ptr(),
            fd_a,
            ImmPointer[UInt8, MutUntrackedOrigin](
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
            Pointer(to=node).unsafe_origin_cast[MutUntrackedOrigin](),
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

    # Mandatory per-seed invariants
    assert_equal(
        slab.local_allocs(),
        slab.local_frees() + slab.remote_reclaimed(),
        String(t"slab leak on DST seed {seed}"),
    )
    assert_true(
        sim.verify_zero_leaks(),
        String(
            t"SimProactor leak on DST seed {seed}:"
            t" alloc={sim.allocated_slabs} freed={sim.freed_slabs} active={sim.active_lease_total()}"
        ),
    )
    assert_true(
        quarantine.is_empty(),
        String(t"non-empty CancelQuarantine on DST seed {seed}"),
    )
    return digest


def test_dst_10000_plus_fault_injection_seeds() raises:
    var slab = SlabAllocator(UInt16(0))
    var aggregate_digest: UInt64 = 0

    for i in range(NUM_DST_SEEDS):
        var seed = UInt64(0x1000 + i)
        var d = _run_seeded_scenario(seed, slab)
        aggregate_digest = _mix_digest(aggregate_digest, d)

    assert_equal(
        slab.local_allocs(), slab.local_frees() + slab.remote_reclaimed()
    )
    assert_true(aggregate_digest != 0)


def test_dst_bit_exact_seed_replay() raises:
    var slab_a = SlabAllocator(UInt16(0))
    var slab_b = SlabAllocator(UInt16(0))

    for i in range(500):
        var seed = UInt64(0xBEEF_0000 + i * 17)
        var d1 = _run_seeded_scenario(seed, slab_a)
        var d2 = _run_seeded_scenario(seed, slab_b)
        assert_equal(
            d1,
            d2,
            String(t"non-deterministic SimProactor replay on seed {seed}"),
        )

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
        assert_true(sim_shard.proactor_ref().verify_zero_leaks())
        _ = sim_exec^
        _ = sim_shard^

    var wall_ms = Float64(clock.now_ns() - t0) / 1_000_000.0
    assert_equal(total_echoed, 50 * 22)
    assert_true(
        wall_ms < 10.0,
        String(
            t"250 simulated seconds took {wall_ms} ms real wall time (expected"
            t" < 10 ms)"
        ),
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
