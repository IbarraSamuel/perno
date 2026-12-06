"""Phase 6 Seeded Protocol, Ring, TimingWheel & SimProactor State-Machine Fuzzer.

Executes `10,000+` deterministic fuzz iterations across:
  1. HTTP/1.1 & RESP incremental pipelined parsers (`12,000` iterations)
  2. `RigtorpSpsc` single-thread & 2-thread wraparound fuzzer (`12,000` iterations)
  3. `TimingWheel` 4-level + overflow insert/cancel/advance oracle (`12,000` steps)
  4. `SimProactor` `SimFaultConfig.chaos()` net/disk/BufLease/cancel fuzzer (`12,000` op steps)
"""

from std.atomic import Atomic, Ordering
from std.collections import Array, List
from std.memory import (
    Allocation,
    Layout,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
)
from std.os import getenv
from std.sys import size_of

from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    TimerNode,
    WorkerHandle,
)
from perno.core.linear import InFlightOp
from perno.mem.wheel import TICK_NS, TICK_SHIFT, TimingWheel
from perno.proactor.sim import SimFaultConfig, SimProactor, Xoshiro256StarStar
from perno.proactor.traits import Proactor
from perno.sync.spsc import RigtorpSpsc
from perno.sys.arch import cpu_relax
from perno.sys.thread import Thread


comptime DEFAULT_FUZZ_SEED: UInt64 = 0x5045524E4F5F4655
comptime FUZZ_ITERS: Int = 12_000


def _parse_env_u64(name: String, default_val: UInt64) -> UInt64:
    var raw = getenv(name)
    if raw.byte_length() == 0:
        return default_val
    var bytes = raw.as_bytes()
    var n = len(bytes)
    var i = 0
    var base = UInt64(10)
    if (
        n >= 2
        and bytes[0] == UInt8(48)
        and (bytes[1] == UInt8(120) or bytes[1] == UInt8(88))
    ):
        base = UInt64(16)
        i = 2
    var acc = UInt64(0)
    var saw = False
    while i < n:
        var b = bytes[i]
        var d: UInt64
        if b >= UInt8(48) and b <= UInt8(57):
            d = UInt64(b - UInt8(48))
        elif base == UInt64(16) and b >= UInt8(97) and b <= UInt8(102):
            d = UInt64(10) + UInt64(b - UInt8(97))
        elif base == UInt64(16) and b >= UInt8(65) and b <= UInt8(70):
            d = UInt64(10) + UInt64(b - UInt8(65))
        else:
            break
        acc = acc * base + d
        saw = True
        i += 1
    return acc if saw else default_val


# ===-----------------------------------------------------------------------===#
# 1. HTTP/1.1 & RESP Incremental State-Machine Parser Fuzzer
# ===-----------------------------------------------------------------------===#


def _fuzz_parse_http_step(
    buf: MutPointer[UInt8, MutUntrackedOrigin], length: Int, mut state: Int
) -> Int:
    """Incremental HTTP/1.1 `\\r\\n\\r\\n` request-frame state machine."""
    var count = 0
    var st = state
    for i in range(length):
        var b = buf[unsafe_offset=i]
        if st == 0:
            if b == 13:
                st = 1
        elif st == 1:
            if b == 10:
                st = 2
            elif b == 13:
                st = 1
            else:
                st = 0
        elif st == 2:
            if b == 13:
                st = 3
            else:
                st = 0
        else:
            if b == 10:
                count += 1
                st = 0
            elif b == 13:
                st = 1
            else:
                st = 0
    state = st
    return count


struct _RespParserState(Defaultable, Movable):
    """Strict incremental RESP array-of-bulk-strings (`*N\\r\\n$L\\r\\n...\\r\\n`) state machine.
    """

    var phase: UInt8  # 0=expect '*', 1=array_len, 2=expect '$', 3=bulk_len, 4=bulk_body, 5=crlf_after_bulk, 6=expect_lf
    var expected_elems: Int
    var cur_elem: Int
    var accum_num: Int
    var bulk_rem: Int
    var saw_cr: Bool
    var malformed: Bool

    def __init__(out self):
        self.phase = 0
        self.expected_elems = 0
        self.cur_elem = 0
        self.accum_num = 0
        self.bulk_rem = 0
        self.saw_cr = False
        self.malformed = False

    def feed(
        mut self, buf: MutPointer[UInt8, MutUntrackedOrigin], length: Int
    ) -> Int:
        var cmds = 0
        for i in range(length):
            var b = buf[unsafe_offset=i]
            if self.phase == 0:
                if b == 42:  # '*'
                    self.phase = 1
                    self.accum_num = 0
                    self.saw_cr = False
                elif b == 43:  # '+' inline status (+PONG\r\n)
                    self.phase = 6
                    self.saw_cr = False
                else:
                    self.malformed = True
                    # Resync on next '*' or '+'
            elif self.phase == 1:
                if b >= 48 and b <= 57:
                    if self.accum_num < 1024:
                        self.accum_num = self.accum_num * 10 + Int(b - 48)
                elif b == 13:
                    self.saw_cr = True
                elif b == 10 and self.saw_cr:
                    self.saw_cr = False
                    if self.accum_num <= 0:
                        self.phase = 0
                    else:
                        self.expected_elems = self.accum_num
                        self.cur_elem = 0
                        self.phase = 2
                else:
                    self.phase = 0
                    self.malformed = True
            elif self.phase == 2:
                if b == 36:  # '$'
                    self.phase = 3
                    self.accum_num = 0
                    self.saw_cr = False
                else:
                    self.phase = 0
                    self.malformed = True
            elif self.phase == 3:
                if b >= 48 and b <= 57:
                    if self.accum_num < 65536:
                        self.accum_num = self.accum_num * 10 + Int(b - 48)
                elif b == 13:
                    self.saw_cr = True
                elif b == 10 and self.saw_cr:
                    self.saw_cr = False
                    self.bulk_rem = self.accum_num
                    self.phase = 4 if self.bulk_rem > 0 else 5
                else:
                    self.phase = 0
                    self.malformed = True
            elif self.phase == 4:
                self.bulk_rem -= 1
                if self.bulk_rem <= 0:
                    self.phase = 5
                    self.saw_cr = False
            elif self.phase == 5:
                if b == 13:
                    self.saw_cr = True
                elif b == 10 and self.saw_cr:
                    self.saw_cr = False
                    self.cur_elem += 1
                    if self.cur_elem >= self.expected_elems:
                        cmds += 1
                        self.phase = 0
                    else:
                        self.phase = 2
                else:
                    self.phase = 0
                    self.malformed = True
            else:  # phase == 6: inline line until \r\n
                if b == 13:
                    self.saw_cr = True
                elif b == 10 and self.saw_cr:
                    self.saw_cr = False
                    cmds += 1
                    self.phase = 0
                else:
                    self.saw_cr = False
        return cmds


def _append_static(
    buf: MutPointer[UInt8, MutUntrackedOrigin],
    mut pos: Int,
    cap: Int,
    s: StaticString,
):
    var st = String(s)
    var n = st.byte_length()
    var sp = st.unsafe_ptr()
    for i in range(n):
        if pos >= cap:
            return
        buf[unsafe_offset=pos] = sp[unsafe_offset=i]
        pos += 1


def _fuzz_parsers(mut rng: Xoshiro256StarStar, iters: Int) raises -> Int:
    comptime CAP: Int = 512
    var buf_alloc = alloc(Layout[UInt8](length=CAP))
    var buf = buf_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var total_frames_parsed = 0

    try:
        for iter_idx in range(iters):
            var pos = 0
            var mode = Int(rng.next_bound(3))
            if mode == 0:
                # Valid pipelined HTTP/1.1 + occasional random header perturbation
                var reps = Int(rng.next_bound(5)) + 1
                for _ in range(reps):
                    _append_static(
                        buf,
                        pos,
                        CAP,
                        "GET /plaintext HTTP/1.1\r\nHost: localhost\r\n\r\n",
                    )
            elif mode == 1:
                # Valid pipelined RESP frames
                var reps = Int(rng.next_bound(8)) + 1
                for _ in range(reps):
                    _append_static(buf, pos, CAP, "*1\r\n$4\r\nPING\r\n")
            else:
                # Adversarial random bytes mixed with protocol tokens
                var n = Int(rng.next_bound(256))
                for _ in range(n):
                    if pos >= CAP:
                        break
                    var pick = Int(rng.next_bound(16))
                    if pick == 0:
                        buf[unsafe_offset=pos] = 13
                    elif pick == 1:
                        buf[unsafe_offset=pos] = 10
                    elif pick == 2:
                        buf[unsafe_offset=pos] = 42  # '*'
                    elif pick == 3:
                        buf[unsafe_offset=pos] = 36  # '$'
                    else:
                        buf[unsafe_offset=pos] = UInt8(rng.next_u64() & 0xFF)
                    pos += 1

            # Whole-buffer vs random chunk-split equivalence check for HTTP/1.1
            var st_whole = 0
            var whole_http = _fuzz_parse_http_step(buf, pos, st_whole)
            var st_inc = 0
            var inc_http = 0
            var off = 0
            while off < pos:
                var step = Int(rng.next_bound(17)) + 1
                if off + step > pos:
                    step = pos - off
                inc_http += _fuzz_parse_http_step(
                    buf.unsafe_offset(off), step, st_inc
                )
                off += step
            if whole_http != inc_http or st_whole != st_inc:
                raise Error(
                    t"HTTP parser incremental mismatch at iter={iter_idx}"
                )

            # Whole-buffer vs random chunk-split equivalence check for RESP
            var rp_whole = _RespParserState()
            var whole_resp = rp_whole.feed(buf, pos)
            var rp_inc = _RespParserState()
            var inc_resp = 0
            off = 0
            while off < pos:
                var step = Int(rng.next_bound(13)) + 1
                if off + step > pos:
                    step = pos - off
                inc_resp += rp_inc.feed(buf.unsafe_offset(off), step)
                off += step
            if whole_resp != inc_resp or rp_whole.phase != rp_inc.phase:
                raise Error(
                    t"RESP parser incremental mismatch at iter={iter_idx}"
                )
            total_frames_parsed += whole_http + whole_resp
    finally:
        dealloc(buf_alloc^)
    return total_frames_parsed


# ===-----------------------------------------------------------------------===#
# 2. RigtorpSpsc State-Machine & Multi-Thread Concurrent Fuzzer
# ===-----------------------------------------------------------------------===#


struct _SpscFuzzArgs(Copyable, Movable):
    var ring: MutPointer[RigtorpSpsc[UInt64, 64], MutUntrackedOrigin]
    var count: UInt64

    def __init__(
        out self,
        ring: MutPointer[RigtorpSpsc[UInt64, 64], MutUntrackedOrigin],
        count: UInt64,
    ):
        self.ring = ring
        self.count = count


def _spsc_fuzz_producer(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_SpscFuzzArgs]()
    var i: UInt64 = 1
    while i <= a[].count:
        if a[].ring[].try_push(i ^ UInt64(0x55AA55AA55AA55AA)):
            i += 1
        else:
            cpu_relax()
    return arg


def _fuzz_spsc(mut rng: Xoshiro256StarStar, iters: Int) raises -> Int:
    # Phase A: Single-thread adversarial push/pop/wraparound vs shadow FIFO
    var ring = RigtorpSpsc[UInt64, 64]()
    var shadow = List[UInt64]()
    var next_seq: UInt64 = 1
    var total_ops = 0

    for _ in range(iters):
        var op = Int(rng.next_bound(3))
        var burst = Int(rng.next_bound(16)) + 1
        if op <= 1:
            for _ in range(burst):
                var pushed = ring.try_push(next_seq)
                if len(shadow) == 64:
                    if pushed:
                        raise Error("RigtorpSpsc pushed past capacity")
                else:
                    if not pushed:
                        raise Error("RigtorpSpsc rejected push when non-full")
                    shadow.append(next_seq)
                    next_seq += 1
                total_ops += 1
        else:
            for _ in range(burst):
                var popped = ring.try_pop()
                if len(shadow) == 0:
                    if case .some(_) = popped:
                        raise Error("RigtorpSpsc popped from empty ring")
                else:
                    guard case .some(val) = popped else:
                        raise Error("RigtorpSpsc missed item in non-empty ring")
                    var exp = shadow[0]
                    _ = shadow.pop(0)
                    if val != exp:
                        raise Error("RigtorpSpsc FIFO ordering mismatch")
                total_ops += 1
        if ring.len() != len(shadow):
            raise Error("RigtorpSpsc len mismatch")

    # Drain remaining
    while len(shadow) > 0:
        guard case .some(val) = ring.try_pop() else:
            raise Error("RigtorpSpsc drain mismatch")
        if val != shadow[0]:
            raise Error("RigtorpSpsc drain mismatch")
        _ = shadow.pop(0)

    # Phase B: 2-thread concurrent SPSC fuzzing
    var ring_alloc = alloc(Layout[RigtorpSpsc[UInt64, 64]](length=1))
    var rptr = ring_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    rptr.unsafe_write(RigtorpSpsc[UInt64, 64]())
    var fargs = _SpscFuzzArgs(rptr, UInt64(iters))
    var fargs_ptr = (
        Pointer(to=fargs)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )

    try:
        var th = Thread.spawn(_spsc_fuzz_producer, fargs_ptr)
        var got: UInt64 = 1
        while got <= UInt64(iters):
            if case .some(val) = rptr[].try_pop():
                var expected = got ^ UInt64(0x55AA55AA55AA55AA)
                if val != expected:
                    _ = th.join()
                    raise Error("Concurrent RigtorpSpsc corruption")
                got += 1
            else:
                cpu_relax()
        _ = th.join()
        _ = fargs
    finally:
        _ = rptr.unsafe_take_pointee()
        dealloc(ring_alloc^)

    return total_ops + iters


# ===-----------------------------------------------------------------------===#
# 3. TimingWheel State-Machine Fuzzer (Insert / Cancel / Advance / Overflow)
# ===-----------------------------------------------------------------------===#


comptime WHEEL_FUZZ_SLOTS: Int = 64


struct _WheelFuzzOracle(Defaultable, not Movable):
    var active: Array[Bool, WHEEL_FUZZ_SLOTS]
    var deadline_tick: Array[UInt64, WHEEL_FUZZ_SLOTS]
    var fired_count: Array[Int, WHEEL_FUZZ_SLOTS]
    var expected_active: Int
    var cur_tick: UInt64

    def __init__(out self):
        self.active = Array[Bool, WHEEL_FUZZ_SLOTS](fill=False)
        self.deadline_tick = Array[UInt64, WHEEL_FUZZ_SLOTS](fill=UInt64(0))
        self.fired_count = Array[Int, WHEEL_FUZZ_SLOTS](fill=0)
        self.expected_active = 0
        self.cur_tick = 0


def _wheel_fuzz_cb(
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var idx = Int(op[].user_tag)
    var oracle = MutPointer[_WheelFuzzOracle, MutUntrackedOrigin](
        unsafe_from_address=Int(worker.shard_ptr)
    )
    if not oracle[].active[idx]:
        # Must never fire an inactive or cancelled node
        oracle[].fired_count[idx] = -999999
        return
    if oracle[].cur_tick < oracle[].deadline_tick[idx]:
        # Must never fire early
        oracle[].fired_count[idx] = -888888
        return
    oracle[].active[idx] = False
    oracle[].expected_active -= 1
    oracle[].fired_count[idx] += 1


def _fuzz_timing_wheel(mut rng: Xoshiro256StarStar, iters: Int) raises -> Int:
    var now_ns: UInt64 = TICK_NS * 100
    var wheel = TimingWheel(now_ns)
    var oracle = _WheelFuzzOracle()
    oracle.cur_tick = now_ns >> TICK_SHIFT

    var nodes = Array[TimerNode, WHEEL_FUZZ_SLOTS]()
    var hdrs = Array[IntrusiveOpHeader, WHEEL_FUZZ_SLOTS]()
    for i in range(WHEEL_FUZZ_SLOTS):
        hdrs[i].reset(OpKind.TIMEOUT, _wheel_fuzz_cb, UInt32(i))

    var wh = WorkerHandle(
        shard_ptr=Pointer(to=oracle)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        now_ns_ptr=Pointer(to=now_ns)
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        shard_id=0,
        inline_depth=0,
        in_block_on=False,
        push_lifo_fn=WorkerHandle.standalone(
            Pointer(to=now_ns).unsafe_origin_cast[MutUntrackedOrigin]()
        ).push_lifo_fn,
        push_fifo_fn=WorkerHandle.standalone(
            Pointer(to=now_ns).unsafe_origin_cast[MutUntrackedOrigin]()
        ).push_fifo_fn,
        schedule_timer_fn=WorkerHandle.standalone(
            Pointer(to=now_ns).unsafe_origin_cast[MutUntrackedOrigin]()
        ).schedule_timer_fn,
        cancel_timer_fn=WorkerHandle.standalone(
            Pointer(to=now_ns).unsafe_origin_cast[MutUntrackedOrigin]()
        ).cancel_timer_fn,
    )

    var total_fired = 0
    for step in range(iters):
        var action = Int(rng.next_bound(10))
        var idx = Int(rng.next_bound(UInt64(WHEEL_FUZZ_SLOTS)))
        var nptr = Pointer(to=nodes[idx]).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var hptr = Pointer(to=hdrs[idx]).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        if action < 4:
            # Insert across all 4 levels + overflow
            var lvl_pick = Int(rng.next_bound(5))
            var delay_ticks: UInt64
            if lvl_pick == 0:
                delay_ticks = rng.next_bound(63)
            elif lvl_pick == 1:
                delay_ticks = 64 + rng.next_bound(3900)
            elif lvl_pick == 2:
                delay_ticks = 4096 + rng.next_bound(200_000)
            elif lvl_pick == 3:
                delay_ticks = 262144 + rng.next_bound(1_000_000)
            else:
                delay_ticks = (UInt64(1) << 24) + rng.next_bound(10_000)
            var delay_ns = delay_ticks * TICK_NS
            if oracle.active[idx]:
                oracle.expected_active -= 1
            wheel.insert(nptr, hptr, delay_ns, now_ns)
            oracle.active[idx] = True
            oracle.deadline_tick[idx] = nptr[].deadline_tick
            oracle.expected_active += 1
        elif action < 7:
            # Cancel (active or already inactive)
            wheel.cancel(nptr)
            if oracle.active[idx]:
                oracle.active[idx] = False
                oracle.expected_active -= 1
        else:
            # Advance clock
            var jump_ns = (rng.next_bound(100) + 1) * TICK_NS
            now_ns += jump_ns
            oracle.cur_tick = now_ns >> TICK_SHIFT
            total_fired += wheel.advance(now_ns, wh)

        if wheel.active_count() != oracle.expected_active:
            raise Error(
                t"TimingWheel active_count mismatch at step={step}:"
                t" wheel={wheel.active_count()} oracle={oracle.expected_active}"
            )
        for k in range(WHEEL_FUZZ_SLOTS):
            if oracle.fired_count[k] < 0:
                raise Error(
                    t"TimingWheel invalid fire (early or cancelled) on slot={k}"
                )

    # Advance past max deadline to drain everything
    now_ns += (UInt64(1) << 25) * TICK_NS
    oracle.cur_tick = now_ns >> TICK_SHIFT
    total_fired += wheel.advance(now_ns, wh)
    if wheel.active_count() != 0 or oracle.expected_active != 0:
        raise Error("TimingWheel failed to drain all timers")
    _ = nodes
    _ = hdrs
    return total_fired


# ===-----------------------------------------------------------------------===#
# 4. SimProactor Chaos State-Machine Fuzzer (10,000+ op steps, 0 leaks)
# ===-----------------------------------------------------------------------===#


def _fuzz_sim_proactor(mut rng: Xoshiro256StarStar, iters: Int) raises -> Int:
    comptime OPS_PER_SEED: Int = 24
    var num_seeds = iters // OPS_PER_SEED
    if num_seeds < 1:
        num_seeds = 1
    var total_ops = 0

    for s in range(num_seeds):
        var seed = rng.next_u64()
        var sim = SimProactor(seed=seed, faults=SimFaultConfig.chaos())
        var now_ns: UInt64 = 0
        var wh = WorkerHandle.standalone(
            Pointer(to=now_ns).unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var pair = sim.create_socket_pair()
        var fd_a = pair[0]
        var fd_b = pair[1]
        var file_fd = sim.create_file(1024)

        var tx_buf = Array[UInt8, 4096](fill=UInt8(0xAB))
        var rx_buf = Array[UInt8, 4096](fill=UInt8(0))
        var tx_imm = (
            tx_buf.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var rx_mut = rx_buf.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        for step in range(OPS_PER_SEED):
            var choice = Int(rng.next_bound(5))
            if choice == 0:
                # SEND_ZC + InFlightOp await or cancel_and_drain
                var send_len = 3072 if (step & 1) == 0 else 256
                var op = InFlightOp[MutUntrackedOrigin, SimProactor](
                    rx_mut,
                    send_len,
                    fd_a,
                    OpKind.SEND_ZC,
                )
                sim.submit_send(op.header_ptr(), fd_a, tx_imm, send_len, wh)
                if rng.chance_pct(35):
                    _ = op^.cancel_and_drain(sim, wh)
                else:
                    try:
                        _ = op^.await_complete(sim, wh)
                    except:
                        pass
            elif choice == 1:
                # Buffered recv + linear BufLease release
                sim.push_rx_bytes(fd_b, tx_imm, 128)
                var hdr = IntrusiveOpHeader()
                var hptr = Pointer(to=hdr).unsafe_origin_cast[
                    MutUntrackedOrigin
                ]()
                sim.submit_recv_buffered(hptr, fd_b, UInt16(0), wh)
                while not hdr.is_done():
                    _ = sim.poll_and_wait(None, wh)
                if hdr.res > 0:
                    var lease = sim.take_lease_or_raise(
                        UInt16(0), hdr.res, hdr.flags
                    )
                    lease^.release(sim)
                _ = hdr
            elif choice == 2:
                # Plain recv with cancel race
                sim.push_rx_bytes(fd_a, tx_imm, 64)
                var op = InFlightOp[MutUntrackedOrigin, SimProactor](
                    rx_mut, 64, fd_a, OpKind.RECV
                )
                sim.submit_recv(op.header_ptr(), fd_a, rx_mut, 64, wh)
                if rng.chance_pct(40):
                    _ = op^.cancel_and_drain(sim, wh)
                else:
                    try:
                        _ = op^.await_complete(sim, wh)
                    except:
                        pass
            elif choice == 3:
                # Disk write + read + fsync
                var wop = InFlightOp[MutUntrackedOrigin, SimProactor](
                    rx_mut, 128, file_fd, OpKind.WRITE_AT
                )
                sim.submit_file_write(
                    wop.header_ptr(), file_fd, tx_imm, 128, Int64(0), wh
                )
                try:
                    _ = wop^.await_complete(sim, wh)
                except:
                    pass
                var rop = InFlightOp[MutUntrackedOrigin, SimProactor](
                    rx_mut, 128, file_fd, OpKind.READ_AT
                )
                sim.submit_file_read(
                    rop.header_ptr(), file_fd, rx_mut, 128, Int64(0), wh
                )
                try:
                    _ = rop^.await_complete(sim, wh)
                except:
                    pass
            else:
                # Direct acquire_buf_lease + IOU_PBUF_RING_INC mark_kernel_done
                var bid = UInt16(step % 16)
                var inc_more = rng.chance_pct(50)
                var lease = sim.acquire_buf_lease(
                    UInt16(0), bid, 64, inc_more=inc_more
                )
                if inc_more:
                    sim.mark_kernel_done(bid)
                lease^.release(sim)
            total_ops += 1

        # Drain any residual sim events and assert zero leaks
        while sim.pending_count() > 0:
            _ = sim.poll_and_wait(None, wh)
        if not sim.verify_zero_leaks():
            raise Error(
                t"SimProactor fuzz leak detected at seed_idx={s} seed={seed}"
            )
        _ = tx_buf
        _ = rx_buf

    return total_ops


# ===-----------------------------------------------------------------------===#
# Main Fuzzer Driver
# ===-----------------------------------------------------------------------===#


def main() raises:
    var seed = _parse_env_u64("PERNO_FUZZ_SEED", DEFAULT_FUZZ_SEED)
    var iters = Int(_parse_env_u64("PERNO_FUZZ_ITERS", UInt64(FUZZ_ITERS)))
    if iters < 64:
        iters = 64
    var rng = Xoshiro256StarStar(seed)
    print(
        t"=== Perno Phase 6 Seeded Fuzzer Suite (seed={seed}, iters={iters})"
        t" ==="
    )

    var parsed = _fuzz_parsers(rng, iters)
    print(
        t"[PASS] HTTP/1.1 & RESP Parser Fuzzer  : {iters} iters,"
        t" frames_parsed={parsed}"
    )

    var spsc_ops = _fuzz_spsc(rng, iters)
    print(
        t"[PASS] RigtorpSpsc State-Machine Fuzzer: {iters} single +"
        t" {iters} threaded ops (total={spsc_ops})"
    )

    var wheel_fired = _fuzz_timing_wheel(rng, iters)
    print(
        t"[PASS] TimingWheel State-Machine Fuzzer: {iters} steps,"
        t" timers_fired={wheel_fired}"
    )

    var sim_ops = _fuzz_sim_proactor(rng, iters)
    print(
        t"[PASS] SimProactor Chaos DST Fuzzer    : {sim_ops} chaos ops, 0 leaks"
    )
    print("ALL FUZZERS PASSED (0 crashes, 0 leaks)!")
