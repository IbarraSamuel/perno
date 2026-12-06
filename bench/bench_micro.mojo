"""Phase 6 Honest Microbenchmark Suite (`pixi run bench-micro`).

Methodology (honest raw timing; see `DESIGN.md` & `PERFORMANCE_IMPACT.md`):
  - Compiled with `mojo build -O3`
  - Pinned to P-core (`QOS_CLASS_USER_INITIATED` on macOS, `sched_setaffinity(0)` on Linux)
  - Warmup iterations before every timed measurement
  - Raw wall-clock timing via `CalibratedClock` with ZERO invalid OOO loop-overhead
    subtraction; DCE prevented with `inlined_assembly` `"r,~{memory}"` / `"=r,0"` barriers
  - `RigtorpSpsc` measured via escaped 1T pointer (verified real `ldar`/`stlr` in ASM),
    2T cross-core single stream, 2T cross-core `B=16` & `B=64` batched streams, and 2T RTT
  - `SlabAllocator` measured on both 1-block LIFO (`free`) and Burst64 (`free_class`)
  - `TimingWheel` measured on both L0+L1 monotonic sweep and realistic mixed L0..L3 (`RandL0-3`)
  - `Heartbeat ComputeCtx` measured on frameless `join_pure` unpromoted fast path,
    real recursive tree-sum via `join_recurse` (1T & multi-core), and `Runtime.compute()` RTT
  - Layer-0 `OpState` reports both static fused `Just|Then` and realistic
    `LetValue + PinnedSlot + 2x IntrusiveOpHeader` indirect callback dispatch
  - Fiber suite reports both `FiberContext` switch (`pop.inline_asm` naked direct-`ret`
    vs `.s` CFI oracle) and zero-alloc `FiberExecutor` spawn+run+recycle (`BL-12`)
  - `perno_alloc_spy_count() == 0` verified across every timed region
"""

from std.atomic import Atomic, Ordering
from std.collections import Array, List
from std.ffi import OwnedDLHandle
from std.memory import (
    Allocation,
    Layout,
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
    forget_deinit,
)
from std.sys import CompilationTarget, inlined_assembly, size_of

from perno.core.combinators import Just, LetValue, PinnedSlot, Then
from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    TimerNode,
    WorkerHandle,
)
from perno.core.traits import OperationState, Receiver, Sender
from perno.core.trampoline import dispatch_deferred
from perno.fiber.context import (
    FiberContext,
    init_context,
    switch_context,
    use_asm_oracle,
)
from perno.fiber.executor import FiberExecutor
from perno.io.tcp import TcpStream
from perno.mem.clock import CalibratedClock
from perno.mem.slab import SlabAllocator
from perno.mem.wheel import TimingWheel
from perno.proactor import DefaultProactor
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.readiness import FdSlot
from perno.proactor.sim import SimProactor
from perno.proactor.traits import ProactorConfig
from perno.sched.heartbeat import ComputeCtx, ComputeWorkerSlot
from perno.sched.runtime import Runtime, RuntimeConfig
from perno.sched.worker import CoreShard
from perno.sync.spsc import RigtorpSpsc
from perno.sys.arch import cpu_relax
from perno.sys.thread import (
    QOS_CLASS_USER_INITIATED,
    QOS_CLASS_USER_INTERACTIVE,
    Thread,
    detect_p_core_count,
    set_current_thread_affinity,
    set_current_thread_qos,
)


comptime WARMUP_ITERS: Int = 100_000
comptime MEASURE_ITERS: Int = 10_000_000
comptime SERIAL_CLOCK_ITERS: Int = 2_000_000
comptime SLAB_BURST_LEN: Int = 64
comptime SPSC_STREAM_SINGLE_ITERS: Int = 4_000_000
comptime SPSC_STREAM_BATCH_ITERS: Int = 10_000_000
comptime SPSC_STREAM_BATCH64_ITERS: Int = 20_000_000
comptime SPSC_BATCH_SIZE: Int = 16
comptime SPSC_BATCH_SIZE_64: Int = 64
comptime SPSC_RTT_ITERS: Int = 1_000_000
comptime FIBER_SWITCH_ITERS: Int = 1_000_000
comptime FIBER_SPAWN_ITERS: Int = 20_000
comptime HB_TREE_N: Int = 16_777_216
comptime RT_COMPUTE_WARMUP: Int = 200
comptime RT_COMPUTE_ITERS: Int = 2_000


@inline(.always)
def _keep_u64(val: UInt64):
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](val)


@inline(.always)
def _opaque_u64(val: UInt64) -> UInt64:
    return inlined_assembly[
        "", UInt64, constraints="=r,0", has_side_effect=False
    ](val)


@inline(.always)
def _serialize_instruction():
    comptime if CompilationTarget.is_arm():
        inlined_assembly[
            "isb", NoneType, constraints="~{memory}", has_side_effect=True
        ]()
    elif CompilationTarget.is_x86():
        inlined_assembly[
            "lfence", NoneType, constraints="~{memory}", has_side_effect=True
        ]()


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


# ===-----------------------------------------------------------------------===#
# 1. CalibratedClock.now_ns (Raw Inlined OOO, Non-Inlined, Serialized ISB)
# ===-----------------------------------------------------------------------===#


@inline(.never)
def _clock_now_ns_noinline(clock: CalibratedClock) -> UInt64:
    return clock.now_ns()


def _bench_clock(
    clock: CalibratedClock, spy: _AllocSpy
) raises -> Tuple[Float64, Float64, Float64, UInt64]:
    var acc: UInt64 = 0
    for _ in range(WARMUP_ITERS):
        acc ^= clock.now_ns()
        _keep_u64(acc)

    spy.reset()
    # 1a. Raw inlined OOO
    var t0 = clock.now_raw()
    for _ in range(MEASURE_ITERS):
        acc ^= clock.now_ns()
        _keep_u64(acc)
    var t1 = clock.now_raw()
    var inlined_ns = Float64(clock.elapsed_ns(t0, t1)) / Float64(MEASURE_ITERS)

    # 1b. Non-inlined call boundary (verifies comptime shift=32 single-extr fast path)
    t0 = clock.now_raw()
    for _ in range(MEASURE_ITERS):
        acc ^= _clock_now_ns_noinline(clock)
        _keep_u64(acc)
    t1 = clock.now_raw()
    var noinline_ns = Float64(clock.elapsed_ns(t0, t1)) / Float64(MEASURE_ITERS)

    # 1c. Serialized ISB/LFENCE timestamp read latency
    t0 = clock.now_raw()
    for _ in range(SERIAL_CLOCK_ITERS):
        _serialize_instruction()
        acc ^= clock.now_ns()
        _keep_u64(acc)
    t1 = clock.now_raw()
    var serialized_ns = Float64(clock.elapsed_ns(t0, t1)) / Float64(
        SERIAL_CLOCK_ITERS
    )

    var allocs = spy.count()
    _keep_u64(acc)
    return (inlined_ns, noinline_ns, serialized_ns, allocs)


# ===-----------------------------------------------------------------------===#
# 2. Layer 0 OpState: Static Fused (Just|Then) & Dynamic (LetValue+PinnedSlot)
# ===-----------------------------------------------------------------------===#


def _then_add1(var x: UInt64) -> UInt64:
    return x + UInt64(1)


def _l0_mul_add(var x: UInt64) -> UInt64:
    return x * UInt64(3) + UInt64(7)


struct _SinkU64Receiver(Receiver):
    var out_ptr: MutPointer[UInt64, MutUntrackedOrigin]

    def __init__(out self, out_ptr: MutPointer[UInt64, MutUntrackedOrigin]):
        self.out_ptr = out_ptr

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        var v = Pointer(to=value).unsafe_bitcast[UInt64]().unsafe_take_pointee()
        forget_deinit(value^)
        self.out_ptr[] = v

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        pass

    def set_stopped(deinit self, mut worker: WorkerHandle):
        pass


struct _FakeAsyncOp[R: Receiver](not Movable, OperationState):
    """Realistic async operation exercising indirect `IntrusiveOpHeader.complete()`.
    """

    var header: IntrusiveOpHeader
    var seed: UInt64
    var recv: MaybeUninit[Self.R]
    var has_recv: Bool

    def __init__(out self, seed: UInt64, var recv: Self.R):
        self.header = IntrusiveOpHeader(OpKind.NOP, Self._on_complete)
        self.seed = seed
        self.recv = MaybeUninit[Self.R](recv^)
        self.has_recv = True

    def start(mut self, mut worker: WorkerHandle):
        var hp = Pointer(to=self.header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        hp[].complete(worker, Int32(1), UInt32(0))

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        if sp[].has_recv:
            sp[].has_recv = False
            var r = sp[].recv.unsafe_ptr().unsafe_take_pointee()
            r^.set_value(worker, sp[].seed + UInt64(res))

    def __deinit__(deinit self):
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct _FakeAsyncSender(Sender):
    comptime Value = UInt64
    comptime Error = IoError
    comptime OpState[R: Receiver] = _FakeAsyncOp[R]
    var seed: UInt64

    def __init__(out self, seed: UInt64):
        self.seed = seed

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self.seed, receiver^)


def _l0_make_second(var x: UInt64) -> _FakeAsyncSender:
    return _FakeAsyncSender(x)


comptime _RealPipeSender = type_of(
    LetValue(Then(_FakeAsyncSender(UInt64(0)), _l0_mul_add), _l0_make_second)
)
comptime _RealPipeOp = _RealPipeSender.OpState[_SinkU64Receiver]


def _bench_l0_opstate(
    clock: CalibratedClock, spy: _AllocSpy
) raises -> Tuple[Float64, Float64, UInt64]:
    var now_ns: UInt64 = 1_000_000
    var wh = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var out_val: UInt64 = 0
    var out_ptr = Pointer(to=out_val).unsafe_origin_cast[MutUntrackedOrigin]()
    var acc: UInt64 = 0

    for i in range(WARMUP_ITERS):
        var seed = _opaque_u64(UInt64(i))
        var op = Then(Just(seed), _then_add1).connect(_SinkU64Receiver(out_ptr))
        op.start(wh)
        acc ^= out_val
        _keep_u64(acc)

    spy.reset()
    # 2a. Static fused Just | Then | start (raw)
    var t0 = clock.now_raw()
    for i in range(MEASURE_ITERS):
        var seed = _opaque_u64(UInt64(i))
        var op = Then(Just(seed), _then_add1).connect(_SinkU64Receiver(out_ptr))
        op.start(wh)
        acc ^= out_val
        _keep_u64(acc)
    var t1 = clock.now_raw()
    var static_fused_ns = Float64(clock.elapsed_ns(t0, t1)) / Float64(
        MEASURE_ITERS
    )

    # 2b. Realistic LetValue + PinnedSlot + 2x IntrusiveOpHeader indirect callback (raw)
    var slot = PinnedSlot[_RealPipeOp]()
    for i in range(WARMUP_ITERS):
        var seed = _opaque_u64(UInt64(i))

        def _mk_w() {imm seed, imm out_ptr} -> _RealPipeOp:
            var s = LetValue(
                Then(_FakeAsyncSender(seed), _l0_mul_add), _l0_make_second
            )
            var s2 = (
                Pointer(to=s)
                .unsafe_bitcast[_RealPipeSender]()
                .unsafe_take_pointee()
            )
            forget_deinit(s^)
            return s2^.connect(_SinkU64Receiver(out_ptr))

        slot.unsafe_write(init_with=_mk_w)
        slot.unsafe_assume_init().start(wh)
        slot.unsafe_deinit_in_place()
        acc ^= out_val
        _keep_u64(acc)

    t0 = clock.now_raw()
    for i in range(MEASURE_ITERS):
        var seed = _opaque_u64(UInt64(i))

        def _mk() {imm seed, imm out_ptr} -> _RealPipeOp:
            var s = LetValue(
                Then(_FakeAsyncSender(seed), _l0_mul_add), _l0_make_second
            )
            var s2 = (
                Pointer(to=s)
                .unsafe_bitcast[_RealPipeSender]()
                .unsafe_take_pointee()
            )
            forget_deinit(s^)
            return s2^.connect(_SinkU64Receiver(out_ptr))

        slot.unsafe_write(init_with=_mk)
        slot.unsafe_assume_init().start(wh)
        slot.unsafe_deinit_in_place()
        acc ^= out_val
        _keep_u64(acc)
    t1 = clock.now_raw()
    var dynamic_ns = Float64(clock.elapsed_ns(t0, t1)) / Float64(MEASURE_ITERS)

    slot^.unsafe_forget()
    var allocs = spy.count()
    _keep_u64(acc)
    return (static_fused_ns, dynamic_ns, allocs)


# ===-----------------------------------------------------------------------===#
# 3. SlabAllocator Local Alloc + Free: Single LIFO & Burst64 (`free_class`)
# ===-----------------------------------------------------------------------===#


def _bench_slab_alloc_free(
    clock: CalibratedClock, spy: _AllocSpy
) raises -> Tuple[Float64, Float64, UInt64]:
    var slab = SlabAllocator(shard_id=0)
    var acc: UInt64 = 0

    for _ in range(WARMUP_ITERS):
        if case .some(p) = slab.alloc_class(0):
            acc ^= UInt64(Int(p))
            slab.free(p)
        _keep_u64(acc)

    spy.reset()
    var t0 = clock.now_raw()
    for _ in range(MEASURE_ITERS):
        if case .some(p) = slab.alloc_class(0):
            acc ^= UInt64(Int(p))
            slab.free(p)
        _keep_u64(acc)
    var t1 = clock.now_raw()
    var single_ns = Float64(clock.elapsed_ns(t0, t1)) / Float64(MEASURE_ITERS)

    # 3b. Burst64 alloc_class + free_class (R2-PERF-09 2-hop `_hot_free[cls]`)
    var burst_ptrs = Array[
        Optional[MutOpaquePointer[MutUntrackedOrigin]], SLAB_BURST_LEN
    ](fill=None)
    for _ in range(256):
        for j in range(SLAB_BURST_LEN):
            burst_ptrs[j] = slab.alloc_class(0)
        for j in range(SLAB_BURST_LEN):
            if case .some(p) = burst_ptrs[j]:
                acc ^= UInt64(Int(p))
                slab.free_class(0, p)
        _keep_u64(acc)

    var bursts = MEASURE_ITERS // SLAB_BURST_LEN
    t0 = clock.now_raw()
    for _ in range(bursts):
        for j in range(SLAB_BURST_LEN):
            burst_ptrs[j] = slab.alloc_class(0)
        for j in range(SLAB_BURST_LEN):
            if case .some(p) = burst_ptrs[j]:
                acc ^= UInt64(Int(p))
                slab.free_class(0, p)
        _keep_u64(acc)
    t1 = clock.now_raw()
    var burst64_ns = Float64(clock.elapsed_ns(t0, t1)) / Float64(
        bursts * SLAB_BURST_LEN
    )

    var allocs = spy.count()
    _keep_u64(acc)
    return (single_ns, burst64_ns, allocs)


# ===-----------------------------------------------------------------------===#
# 4. TimingWheel O(1) Insert + Cancel: L0+L1 Sweep & Realistic Mixed L0..L3
# ===-----------------------------------------------------------------------===#


def _bench_wheel_insert_cancel(
    clock: CalibratedClock, spy: _AllocSpy
) raises -> Tuple[Float64, Float64, UInt64]:
    var now_ns: UInt64 = 1_000_000_000
    var wheel = TimingWheel(now_ns)
    var hdr = IntrusiveOpHeader()
    var node = TimerNode()
    var hdr_ptr = Pointer(to=hdr).unsafe_origin_cast[MutUntrackedOrigin]()
    var node_ptr = Pointer(to=node).unsafe_origin_cast[MutUntrackedOrigin]()
    var acc: UInt64 = 0

    for i in range(WARMUP_ITERS):
        var delay = UInt64(((i & 1023) + 1) * 300_000)
        wheel.insert(node_ptr, hdr_ptr, delay, now_ns)
        acc ^= UInt64(wheel.active_count())
        wheel.cancel(node_ptr)
        _keep_u64(acc)

    spy.reset()
    var t0 = clock.now_raw()
    for i in range(MEASURE_ITERS):
        var delay = UInt64(((i & 1023) + 1) * 300_000)
        wheel.insert(node_ptr, hdr_ptr, delay, now_ns)
        acc ^= UInt64(wheel.active_count())
        wheel.cancel(node_ptr)
        _keep_u64(acc)
    var t1 = clock.now_raw()
    var sweep_ns = Float64(clock.elapsed_ns(t0, t1)) / Float64(MEASURE_ITERS)

    # 4b. Realistic mixed L0..L3 timeouts (branchless level select, R2-PERF-08)
    var rand_delays = Array[UInt64, 1024](fill=UInt64(0))
    var rng: UInt64 = 0x9E37_79B9_7F4A_7C15
    for i in range(1024):
        rng ^= rng << UInt64(13)
        rng ^= rng >> UInt64(7)
        rng ^= rng << UInt64(17)
        var lvl = Int(rng & UInt64(3))
        var ticks: UInt64
        if lvl == 0:
            ticks = ((rng >> UInt64(8)) & UInt64(63)) + UInt64(1)
        elif lvl == 1:
            ticks = ((rng >> UInt64(8)) & UInt64(4095)) + UInt64(64)
        elif lvl == 2:
            ticks = ((rng >> UInt64(8)) & UInt64(262143)) + UInt64(4096)
        else:
            ticks = ((rng >> UInt64(8)) & UInt64(8388607)) + UInt64(262144)
        rand_delays[i] = ticks << UInt64(18)

    var dptr = rand_delays.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    for i in range(WARMUP_ITERS):
        wheel.insert(node_ptr, hdr_ptr, dptr[unsafe_offset=i & 1023], now_ns)
        acc ^= UInt64(wheel.active_count())
        wheel.cancel(node_ptr)
        _keep_u64(acc)

    t0 = clock.now_raw()
    for i in range(MEASURE_ITERS):
        wheel.insert(node_ptr, hdr_ptr, dptr[unsafe_offset=i & 1023], now_ns)
        acc ^= UInt64(wheel.active_count())
        wheel.cancel(node_ptr)
        _keep_u64(acc)
    t1 = clock.now_raw()
    var rand_l03_ns = Float64(clock.elapsed_ns(t0, t1)) / Float64(MEASURE_ITERS)

    var allocs = spy.count()
    _keep_u64(acc)
    _ = hdr
    _ = node
    return (sweep_ns, rand_l03_ns, allocs)


# ===-----------------------------------------------------------------------===#
# 5. Local CoreShard Spawn + LIFO Dispatch (Raw)
# ===-----------------------------------------------------------------------===#


def _shard_task_noop(
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    op[].user_tag += 1


def _bench_shard_lifo(
    clock: CalibratedClock, spy: _AllocSpy
) raises -> Tuple[Float64, UInt64]:
    var shard = CoreShard[SimProactor](shard_id=0)
    var wh = shard.worker_handle()
    var hdr = IntrusiveOpHeader(OpKind.TASK, _shard_task_noop)
    var hdr_ptr = Pointer(to=hdr).unsafe_origin_cast[MutUntrackedOrigin]()
    var acc: UInt64 = 0

    for _ in range(WARMUP_ITERS):
        shard.push_lifo(hdr_ptr)
        var rn_opt = shard.runnext
        if case .some(op_ptr) = rn_opt:
            shard.runnext = None
            dispatch_deferred(wh, op_ptr)
        acc ^= UInt64(hdr.user_tag)
        _keep_u64(acc)

    spy.reset()
    var t0 = clock.now_raw()
    for _ in range(MEASURE_ITERS):
        shard.push_lifo(hdr_ptr)
        var rn_opt = shard.runnext
        if case .some(op_ptr) = rn_opt:
            shard.runnext = None
            dispatch_deferred(wh, op_ptr)
        acc ^= UInt64(hdr.user_tag)
        _keep_u64(acc)
    var t1 = clock.now_raw()
    var allocs = spy.count()
    _keep_u64(acc)
    _ = shard
    return (Float64(clock.elapsed_ns(t0, t1)) / Float64(MEASURE_ITERS), allocs)


# ===-----------------------------------------------------------------------===#
# 6. RigtorpSpsc Honest Suite: Escaped 1T + 2T Stream (Single & B=16) + 2T RTT
# ===-----------------------------------------------------------------------===#


@inline(.never)
def _spsc_escaped_1t_kernel(
    ring: MutPointer[RigtorpSpsc[UInt64, 256], MutUntrackedOrigin],
    clock: CalibratedClock,
    n: Int,
) -> Float64:
    """Escaped-pointer 1T SPSC kernel (verifiable `ldar`/`stlr` in `-O3` ASM).
    """
    var acc: UInt64 = 0
    var v: UInt64 = 0
    for i in range(WARMUP_ITERS):
        _ = ring[].try_push(UInt64(i))
        if ring[].try_pop_into(v):
            acc ^= v
        _keep_u64(acc)

    var t0 = clock.now_raw()
    for i in range(n):
        _ = ring[].try_push(UInt64(i))
        if ring[].try_pop_into(v):
            acc ^= v
        _keep_u64(acc)
    var t1 = clock.now_raw()
    _keep_u64(acc)
    return Float64(clock.elapsed_ns(t0, t1)) / Float64(n)


@fieldwise_init
struct _SpscStreamSingleArgs(Copyable, Movable):
    var ring: MutPointer[RigtorpSpsc[UInt64, 256], MutUntrackedOrigin]
    var n: Int
    var ready: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var go: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var exit_ok: MutPointer[Atomic[UInt8], MutUntrackedOrigin]


def _spsc_stream_single_prod(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    comptime if CompilationTarget.is_macos():
        _ = set_current_thread_qos(QOS_CLASS_USER_INITIATED)
    elif CompilationTarget.is_linux():
        _ = set_current_thread_affinity(1)
    var a = arg.unsafe_bitcast[_SpscStreamSingleArgs]()
    a[].ready[].store[ordering=Ordering.release](UInt8(1))
    while a[].go[].load[ordering=Ordering.acquire]() == UInt8(0):
        cpu_relax()
    var r = a[].ring
    var n = a[].n
    for i in range(n):
        while not r[].try_push(UInt64(i)):
            pass
    while a[].exit_ok[].load[ordering=Ordering.acquire]() == UInt8(0):
        cpu_relax()
    return arg


@fieldwise_init
struct _SpscStreamBatchArgs(Copyable, Movable):
    var ring: MutPointer[RigtorpSpsc[UInt64, 1024], MutUntrackedOrigin]
    var n: Int
    var ready: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var go: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var exit_ok: MutPointer[Atomic[UInt8], MutUntrackedOrigin]


def _spsc_stream_batch_prod[
    B: Int
](
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[
    MutUntrackedOrigin
]:
    comptime if CompilationTarget.is_macos():
        _ = set_current_thread_qos(QOS_CLASS_USER_INTERACTIVE)
    elif CompilationTarget.is_linux():
        _ = set_current_thread_affinity(1)
    var a = arg.unsafe_bitcast[_SpscStreamBatchArgs]()
    var batch = Array[UInt64, B](fill=UInt64(0))
    var bptr = batch.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    a[].ready[].store[ordering=Ordering.release](UInt8(1))
    while a[].go[].load[ordering=Ordering.acquire]() == UInt8(0):
        cpu_relax()
    var r = a[].ring
    var n = a[].n
    var sent = 0
    while sent < n:
        var chunk = B if (n - sent) >= B else (n - sent)
        for j in range(chunk):
            bptr[unsafe_offset=j] = UInt64(sent + j)
        var off = 0
        while off < chunk:
            var pushed = r[].try_push_batch(
                bptr.unsafe_offset(off), chunk - off
            )
            if pushed > 0:
                off += pushed
        sent += chunk
    while a[].exit_ok[].load[ordering=Ordering.acquire]() == UInt8(0):
        cpu_relax()
    return arg


@fieldwise_init
struct _SpscRttArgs(Copyable, Movable):
    var a_to_b: MutPointer[RigtorpSpsc[UInt64, 256], MutUntrackedOrigin]
    var b_to_a: MutPointer[RigtorpSpsc[UInt64, 256], MutUntrackedOrigin]
    var n: Int
    var ready: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var go: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var exit_ok: MutPointer[Atomic[UInt8], MutUntrackedOrigin]


def _spsc_rtt_pong(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    comptime if CompilationTarget.is_macos():
        _ = set_current_thread_qos(QOS_CLASS_USER_INTERACTIVE)
    elif CompilationTarget.is_linux():
        _ = set_current_thread_affinity(1)
    var a = arg.unsafe_bitcast[_SpscRttArgs]()
    a[].ready[].store[ordering=Ordering.release](UInt8(1))
    while a[].go[].load[ordering=Ordering.acquire]() == UInt8(0):
        cpu_relax()
    var rx = a[].a_to_b
    var tx = a[].b_to_a
    var n = a[].n
    var v: UInt64 = 0
    for _ in range(n):
        while not rx[].try_pop_into(v):
            pass
        while not tx[].try_push(v + UInt64(1)):
            pass
    while a[].exit_ok[].load[ordering=Ordering.acquire]() == UInt8(0):
        cpu_relax()
    return arg


def _bench_rigtorp_spsc_suite(
    clock: CalibratedClock, spy: _AllocSpy
) raises -> Tuple[Float64, Float64, Float64, Float64, Float64, UInt64]:
    var r256_a = alloc(Layout[RigtorpSpsc[UInt64, 256]](length=1))
    var r256_b = alloc(Layout[RigtorpSpsc[UInt64, 256]](length=1))
    var r1024_a = alloc(Layout[RigtorpSpsc[UInt64, 1024]](length=1))
    var r1024_b = alloc(Layout[RigtorpSpsc[UInt64, 1024]](length=1))
    var ring_a = r256_a.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var ring_b = r256_b.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var ring_batch = r1024_a.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var ring_batch64 = r1024_b.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    ring_a.unsafe_write(RigtorpSpsc[UInt64, 256]())
    ring_b.unsafe_write(RigtorpSpsc[UInt64, 256]())
    ring_batch.unsafe_write(RigtorpSpsc[UInt64, 1024]())
    ring_batch64.unsafe_write(RigtorpSpsc[UInt64, 1024]())

    var esc_1t_ns: Float64
    var stream_single_ns: Float64
    var stream_batch_ns: Float64
    var stream_batch64_ns: Float64
    var rtt_ns: Float64
    var total_allocs: UInt64 = 0

    try:
        # 6a. Escaped 1T (real ldar/stlr in ASM)
        spy.reset()
        esc_1t_ns = _spsc_escaped_1t_kernel(ring_a, clock, MEASURE_ITERS)
        total_allocs += spy.count()

        # 6b. 2T Cross-Core Single Stream (CAP=256)
        var ready1 = _PaddedAtomicU8()
        var go1 = _PaddedAtomicU8()
        var exit1 = _PaddedAtomicU8()
        var s_args = _SpscStreamSingleArgs(
            ring_a,
            SPSC_STREAM_SINGLE_ITERS,
            Pointer(to=ready1.val).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=go1.val).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=exit1.val).unsafe_origin_cast[MutUntrackedOrigin](),
        )
        var th1 = Thread.spawn(
            _spsc_stream_single_prod,
            Pointer(to=s_args)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        while ready1.val.load[ordering=Ordering.acquire]() == UInt8(0):
            cpu_relax()
        spy.reset()
        var t0 = clock.now_raw()
        go1.val.store[ordering=Ordering.release](UInt8(1))
        var s_acc: UInt64 = 0
        var out_v: UInt64 = 0
        for _ in range(SPSC_STREAM_SINGLE_ITERS):
            while not ring_a[].try_pop_into(out_v):
                pass
            s_acc ^= out_v
        var t1 = clock.now_raw()
        total_allocs += spy.count()
        exit1.val.store[ordering=Ordering.release](UInt8(1))
        _ = th1.join()
        _ = s_args
        _ = ready1
        _ = go1
        _ = exit1
        _keep_u64(s_acc)
        stream_single_ns = Float64(clock.elapsed_ns(t0, t1)) / Float64(
            SPSC_STREAM_SINGLE_ITERS
        )

        # 6c. 2T Cross-Core Batched Stream (B=16, CAP=1024, P+P QoS)
        comptime if CompilationTarget.is_macos():
            _ = set_current_thread_qos(QOS_CLASS_USER_INTERACTIVE)
        var ready2 = _PaddedAtomicU8()
        var go2 = _PaddedAtomicU8()
        var exit2 = _PaddedAtomicU8()
        var b_args = _SpscStreamBatchArgs(
            ring_batch,
            SPSC_STREAM_BATCH_ITERS,
            Pointer(to=ready2.val).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=go2.val).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=exit2.val).unsafe_origin_cast[MutUntrackedOrigin](),
        )
        var pop_buf = Array[UInt64, SPSC_BATCH_SIZE](fill=UInt64(0))
        var pop_ptr = pop_buf.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var th2 = Thread.spawn(
            _spsc_stream_batch_prod[SPSC_BATCH_SIZE],
            Pointer(to=b_args)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        while ready2.val.load[ordering=Ordering.acquire]() == UInt8(0):
            cpu_relax()
        spy.reset()
        t0 = clock.now_raw()
        go2.val.store[ordering=Ordering.release](UInt8(1))
        var b_acc: UInt64 = 0
        var got = 0
        while got < SPSC_STREAM_BATCH_ITERS:
            var popped = ring_batch[].try_pop_batch(pop_ptr, SPSC_BATCH_SIZE)
            for j in range(popped):
                b_acc ^= pop_ptr[unsafe_offset=j]
            got += popped
        t1 = clock.now_raw()
        total_allocs += spy.count()
        exit2.val.store[ordering=Ordering.release](UInt8(1))
        _ = th2.join()
        _ = b_args
        _ = ready2
        _ = go2
        _ = exit2
        _keep_u64(b_acc)
        stream_batch_ns = Float64(clock.elapsed_ns(t0, t1)) / Float64(
            SPSC_STREAM_BATCH_ITERS
        )

        # 6d. 2T Cross-Core Batched Stream (B=64, CAP=1024, R2-PERF-06)
        var ready2b = _PaddedAtomicU8()
        var go2b = _PaddedAtomicU8()
        var exit2b = _PaddedAtomicU8()
        var b64_args = _SpscStreamBatchArgs(
            ring_batch64,
            SPSC_STREAM_BATCH64_ITERS,
            Pointer(to=ready2b.val).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=go2b.val).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=exit2b.val).unsafe_origin_cast[MutUntrackedOrigin](),
        )
        var pop_buf64 = Array[UInt64, SPSC_BATCH_SIZE_64](fill=UInt64(0))
        var pop_ptr64 = pop_buf64.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var th2b = Thread.spawn(
            _spsc_stream_batch_prod[SPSC_BATCH_SIZE_64],
            Pointer(to=b64_args)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        while ready2b.val.load[ordering=Ordering.acquire]() == UInt8(0):
            cpu_relax()
        spy.reset()
        t0 = clock.now_raw()
        go2b.val.store[ordering=Ordering.release](UInt8(1))
        var b64_acc: UInt64 = 0
        var got64 = 0
        while got64 < SPSC_STREAM_BATCH64_ITERS:
            var popped = ring_batch64[].try_pop_batch(
                pop_ptr64, SPSC_BATCH_SIZE_64
            )
            for j in range(popped):
                b64_acc ^= pop_ptr64[unsafe_offset=j]
            got64 += popped
        t1 = clock.now_raw()
        total_allocs += spy.count()
        exit2b.val.store[ordering=Ordering.release](UInt8(1))
        _ = th2b.join()
        _ = b64_args
        _ = ready2b
        _ = go2b
        _ = exit2b
        _keep_u64(b64_acc)
        stream_batch64_ns = Float64(clock.elapsed_ns(t0, t1)) / Float64(
            SPSC_STREAM_BATCH64_ITERS
        )

        # 6e. 2T Cross-Core Ping-Pong RTT (try_pop_into, CAP=256)
        var ready3 = _PaddedAtomicU8()
        var go3 = _PaddedAtomicU8()
        var exit3 = _PaddedAtomicU8()
        var r_args = _SpscRttArgs(
            ring_a,
            ring_b,
            SPSC_RTT_ITERS,
            Pointer(to=ready3.val).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=go3.val).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=exit3.val).unsafe_origin_cast[MutUntrackedOrigin](),
        )
        var th3 = Thread.spawn(
            _spsc_rtt_pong,
            Pointer(to=r_args)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        while ready3.val.load[ordering=Ordering.acquire]() == UInt8(0):
            cpu_relax()
        spy.reset()
        t0 = clock.now_raw()
        go3.val.store[ordering=Ordering.release](UInt8(1))
        var p_acc: UInt64 = 0
        var p_out: UInt64 = 0
        for i in range(SPSC_RTT_ITERS):
            while not ring_a[].try_push(UInt64(i)):
                pass
            while not ring_b[].try_pop_into(p_out):
                pass
            p_acc ^= p_out
        t1 = clock.now_raw()
        total_allocs += spy.count()
        exit3.val.store[ordering=Ordering.release](UInt8(1))
        _ = th3.join()
        _ = r_args
        _ = ready3
        _ = go3
        _ = exit3
        _keep_u64(p_acc)
        rtt_ns = Float64(clock.elapsed_ns(t0, t1)) / Float64(SPSC_RTT_ITERS)
        comptime if CompilationTarget.is_macos():
            _ = set_current_thread_qos(QOS_CLASS_USER_INITIATED)
    finally:
        ring_a.unsafe_deinit_pointee()
        ring_b.unsafe_deinit_pointee()
        ring_batch.unsafe_deinit_pointee()
        ring_batch64.unsafe_deinit_pointee()
        dealloc(r256_a^)
        dealloc(r256_b^)
        dealloc(r1024_a^)
        dealloc(r1024_b^)

    return (
        esc_1t_ns,
        stream_single_ns,
        stream_batch_ns,
        stream_batch64_ns,
        rtt_ns,
        total_allocs,
    )


# ===-----------------------------------------------------------------------===#
# 7. Heartbeat ComputeCtx: Frameless `join_pure` + Recursive `join_recurse`
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _TreeRange(Copyable, Deinitable, Movable):
    var lo: Int
    var hi: Int


@inline(.always)
def _hb_leaf_sum(lo: Int, hi: Int) -> Int64:
    var s: Int64 = 0
    for i in range(lo, hi):
        s += Int64(i)
        s = inlined_assembly[
            "", Int64, constraints="=r,0", has_side_effect=True
        ](s)
    return s


def _hb_tree_sum_seq(lo: Int, hi: Int) -> Int64:
    if hi - lo <= 128:
        return _hb_leaf_sum(lo, hi)
    var mid = lo + (hi - lo) // 2
    return _hb_tree_sum_seq(lo, mid) + _hb_tree_sum_seq(mid, hi)


def _hb_tree_sum_recurse(mut ctx: ComputeCtx, r: _TreeRange) -> Int64:
    if r.hi - r.lo <= 128:
        return _hb_leaf_sum(r.lo, r.hi)
    var mid = r.lo + (r.hi - r.lo) // 2
    var pair = ctx.join_recurse(
        _hb_tree_sum_recurse, _TreeRange(r.lo, mid), _TreeRange(mid, r.hi)
    )
    return pair[0] + pair[1]


@fieldwise_init
struct _HbMicroWorkerArgs(Copyable, Movable):
    var local_slot: MutPointer[ComputeWorkerSlot, MutUntrackedOrigin]
    var all_slots: MutPointer[ComputeWorkerSlot, MutUntrackedOrigin]
    var num_workers: Int
    var worker_id: UInt16
    var idle: MutPointer[Atomic[Int], MutUntrackedOrigin]
    var stop: MutPointer[Atomic[UInt8], MutUntrackedOrigin]


def _hb_micro_worker(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    comptime if CompilationTarget.is_macos():
        _ = set_current_thread_qos(QOS_CLASS_USER_INITIATED)
    var a = arg.unsafe_bitcast[_HbMicroWorkerArgs]()
    var ctx = ComputeCtx(
        a[].local_slot, a[].all_slots, a[].num_workers, a[].idle, a[].worker_id
    )
    _ = a[].idle[].fetch_add[ordering=Ordering.release](1)
    while a[].stop[].load[ordering=Ordering.acquire]() == UInt8(0):
        if not ctx.try_steal_any(adjust_idle=True):
            cpu_relax()
    _ = a[].idle[].fetch_sub[ordering=Ordering.release](1)
    return arg


def _bench_heartbeat_suite(
    clock: CalibratedClock, spy: _AllocSpy
) raises -> Tuple[Float64, Float64, Float64, Float64, Int, UInt64]:
    var num_workers = detect_p_core_count()
    if num_workers > 4:
        num_workers = 4
    if num_workers < 2:
        num_workers = 2

    var slots_alloc = alloc(Layout[ComputeWorkerSlot](length=num_workers))
    var slots = slots_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    for w in range(num_workers):

        def _mk_slot() -> ComputeWorkerSlot:
            return ComputeWorkerSlot()

        slots.unsafe_offset(w).unsafe_write(init_with=_mk_slot)

    var idle = _PaddedAtomicInt()
    var stop = _PaddedAtomicU8()
    var idle_p = Pointer(to=idle.val).unsafe_origin_cast[MutUntrackedOrigin]()
    var stop_p = Pointer(to=stop.val).unsafe_origin_cast[MutUntrackedOrigin]()

    var join_pure_ns: Float64
    var tree_seq_ms: Float64
    var tree_1t_ms: Float64
    var tree_par_ms: Float64
    var total_allocs: UInt64 = 0

    var w_args = List[_HbMicroWorkerArgs](capacity=num_workers - 1)
    var w_threads = List[Thread](capacity=num_workers - 1)
    var spawned = 0

    try:
        # 7a. Frameless `join_pure` unpromoted fast path (raw, opaque non-foldable leaves)
        var ctx_1t = ComputeCtx(slots, slots, 1, idle_p, UInt16(0))
        var acc: UInt64 = 0
        for i in range(WARMUP_ITERS):
            var a_v = _opaque_u64(UInt64(i))
            var b_v = _opaque_u64(UInt64(i + 1))

            def _l_w(mut c: ComputeCtx) {imm a_v} -> UInt64:
                return a_v + UInt64(1)

            def _r_w(mut c: ComputeCtx) {imm b_v} -> UInt64:
                return b_v + UInt64(2)

            var res = ctx_1t.join_pure(_l_w, _r_w)
            acc ^= res[0] + res[1]
            _keep_u64(acc)

        spy.reset()
        var t0 = clock.now_raw()
        for i in range(MEASURE_ITERS):
            var a_v = _opaque_u64(UInt64(i))
            var b_v = _opaque_u64(UInt64(i + 1))

            def _l(mut c: ComputeCtx) {imm a_v} -> UInt64:
                return a_v + UInt64(1)

            def _r(mut c: ComputeCtx) {imm b_v} -> UInt64:
                return b_v + UInt64(2)

            var res = ctx_1t.join_pure(_l, _r)
            acc ^= res[0] + res[1]
            _keep_u64(acc)
        var t1 = clock.now_raw()
        total_allocs += spy.count()
        _keep_u64(acc)
        join_pure_ns = Float64(clock.elapsed_ns(t0, t1)) / Float64(
            MEASURE_ITERS
        )

        # 7b. Real recursive tree-sum (HB_TREE_N nodes): Seq vs 1T join_recurse vs NT join_recurse
        var expected = Int64(HB_TREE_N) * Int64(HB_TREE_N - 1) // 2
        # Warmup
        if _hb_tree_sum_seq(0, HB_TREE_N) != expected:
            raise Error("HB seq tree-sum mismatch")

        spy.reset()
        t0 = clock.now_raw()
        for _ in range(4):
            var s = _hb_tree_sum_seq(0, HB_TREE_N)
            if s != expected:
                raise Error("HB seq tree-sum mismatch")
        t1 = clock.now_raw()
        total_allocs += spy.count()
        tree_seq_ms = Float64(clock.elapsed_ns(t0, t1)) / 4_000_000.0

        spy.reset()
        t0 = clock.now_raw()
        for _ in range(4):
            var s = _hb_tree_sum_recurse(ctx_1t, _TreeRange(0, HB_TREE_N))
            if s != expected:
                raise Error("HB 1T join_recurse mismatch")
        t1 = clock.now_raw()
        total_allocs += spy.count()
        tree_1t_ms = Float64(clock.elapsed_ns(t0, t1)) / 4_000_000.0

        for w in range(1, num_workers):
            w_args.append(
                _HbMicroWorkerArgs(
                    slots.unsafe_offset(w),
                    slots,
                    num_workers,
                    UInt16(w),
                    idle_p,
                    stop_p,
                )
            )
        for i in range(num_workers - 1):
            w_threads.append(
                Thread.spawn(
                    _hb_micro_worker,
                    Pointer(to=w_args[i])
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin](),
                )
            )
            spawned += 1
        while idle.val.load[ordering=Ordering.acquire]() < num_workers - 1:
            cpu_relax()

        var ctx_par = ComputeCtx(slots, slots, num_workers, idle_p, UInt16(0))
        # Warmup parallel
        if _hb_tree_sum_recurse(ctx_par, _TreeRange(0, HB_TREE_N)) != expected:
            raise Error("HB parallel warmup mismatch")

        spy.reset()
        t0 = clock.now_raw()
        for _ in range(4):
            var s = _hb_tree_sum_recurse(ctx_par, _TreeRange(0, HB_TREE_N))
            if s != expected:
                raise Error("HB parallel join_recurse mismatch")
        t1 = clock.now_raw()
        total_allocs += spy.count()
        tree_par_ms = Float64(clock.elapsed_ns(t0, t1)) / 4_000_000.0
    finally:
        stop.val.store[ordering=Ordering.release](UInt8(1))
        for i in range(spawned):
            _ = w_threads[i].join()
        _ = w_args^
        _ = idle
        _ = stop
        for w in range(num_workers):
            slots.unsafe_offset(w).unsafe_deinit_pointee()
        dealloc(slots_alloc^)

    return (
        join_pure_ns,
        tree_seq_ms,
        tree_1t_ms,
        tree_par_ms,
        num_workers,
        total_allocs,
    )


def _rt_short_compute_task(mut ctx: ComputeCtx) -> Int:
    return Int(ctx.worker_id) + 1


def _bench_runtime_compute_rtt(
    clock: CalibratedClock, spy: _AllocSpy
) raises -> Tuple[Float64, UInt64]:
    """Benchmarks `Runtime.compute()` short-task RTT (R2-PERF-03, 0 allocs)."""
    var cfg = RuntimeConfig()
    var n_p = detect_p_core_count()
    cfg.num_p_shards = 4 if n_p >= 4 else (2 if n_p >= 2 else 1)
    var rt = Runtime[DefaultProactor](cfg)
    rt.start()
    var acc: UInt64 = 0
    var us_per_call: Float64
    var allocs: UInt64
    try:
        for _ in range(RT_COMPUTE_WARMUP):
            acc ^= UInt64(rt.compute(_rt_short_compute_task))
            _keep_u64(acc)
        spy.reset()
        var t0 = clock.now_raw()
        for _ in range(RT_COMPUTE_ITERS):
            acc ^= UInt64(rt.compute(_rt_short_compute_task))
            _keep_u64(acc)
        var t1 = clock.now_raw()
        allocs = spy.count()
        us_per_call = (
            Float64(clock.elapsed_ns(t0, t1))
            / Float64(RT_COMPUTE_ITERS)
            / 1000.0
        )
    finally:
        rt.shutdown()
    _keep_u64(acc)
    return (us_per_call, allocs)


# ===-----------------------------------------------------------------------===#
# 8. Stackful Fiber Suite: Context Switch (BL-16) & Spawn+Run+Recycle (BL-12)
# ===-----------------------------------------------------------------------===#


struct _FiberPingArgs(Defaultable, not Movable):
    var main_ctx: FiberContext
    var fiber_ctx: FiberContext
    var counter: UInt64
    var stop: Bool

    def __init__(out self):
        self.main_ctx = FiberContext()
        self.fiber_ctx = FiberContext()
        self.counter = 0
        self.stop = False


def _fiber_ping_entry(raw_arg: MutOpaquePointer[MutUntrackedOrigin]):
    var args = raw_arg.unsafe_bitcast[_FiberPingArgs]()
    var m_ptr = Pointer(to=args[].main_ctx).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var f_ptr = Pointer(to=args[].fiber_ctx).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    while not args[].stop:
        args[].counter += 1
        switch_context(f_ptr, m_ptr)
    switch_context(f_ptr, m_ptr)


def _bench_fiber_switch(
    clock: CalibratedClock, spy: _AllocSpy
) raises -> Tuple[Float64, UInt64]:
    var stack_alloc = alloc(Layout[UInt8](length=65536))
    var stack_top = (UInt(Int(stack_alloc.unsafe_ptr())) + UInt(65536)) & ~UInt(
        15
    )

    var args = _FiberPingArgs()
    var args_ptr = Pointer(to=args).unsafe_origin_cast[MutUntrackedOrigin]()
    var m_ptr = Pointer(to=args.main_ctx).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var f_ptr = Pointer(to=args.fiber_ctx).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    init_context(
        args.fiber_ctx,
        stack_top,
        _fiber_ping_entry,
        args_ptr.unsafe_bitcast[NoneType](),
    )

    for _ in range(WARMUP_ITERS):
        switch_context(m_ptr, f_ptr)

    spy.reset()
    var t0 = clock.now_raw()
    for _ in range(FIBER_SWITCH_ITERS):
        switch_context(m_ptr, f_ptr)
    var t1 = clock.now_raw()
    var allocs = spy.count()

    args.stop = True
    switch_context(m_ptr, f_ptr)
    _keep_u64(args.counter)
    dealloc(stack_alloc^)

    # Each loop iteration performs 2 context switches (main -> fiber -> main)
    var total_ns = clock.elapsed_ns(t0, t1)
    return (Float64(total_ns) / Float64(FIBER_SWITCH_ITERS * 2), allocs)


def _noop_fiber_entry(
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var cnt = arg.unsafe_bitcast[UInt64]()
    cnt[] += 1


def _bench_fiber_spawn_recycle(
    clock: CalibratedClock, spy: _AllocSpy
) raises -> Tuple[Float64, UInt64]:
    """Benchmarks BL-12 zero-alloc stack-top CB + lazy madvise Fiber lifecycle.
    """
    var ran_count: UInt64 = 0
    var cnt_ptr = (
        Pointer(to=ran_count)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var total_ns: UInt64
    var allocs: UInt64

    comptime if CompilationTarget.is_macos():
        var proactor = KqueueProactor(ProactorConfig())
        var exec = FiberExecutor[KqueueProactor](
            proactor, max_cached_stacks=64, warm_stack_watermark=16
        )
        # Pre-warm 1 cached stack before timed region
        for _ in range(16):
            _ = exec.spawn_fiber(_noop_fiber_entry, cnt_ptr)
            exec.run_until_idle()

        spy.reset()
        var t0 = clock.now_raw()
        for _ in range(FIBER_SPAWN_ITERS):
            _ = exec.spawn_fiber(_noop_fiber_entry, cnt_ptr)
            exec.run_until_idle()
        var t1 = clock.now_raw()
        allocs = spy.count()
        total_ns = clock.elapsed_ns(t0, t1)
        _ = exec^
    else:
        var proactor = SimProactor()
        var exec = FiberExecutor[SimProactor](
            proactor, max_cached_stacks=64, warm_stack_watermark=16
        )
        for _ in range(16):
            _ = exec.spawn_fiber(_noop_fiber_entry, cnt_ptr)
            exec.run_until_idle()

        spy.reset()
        var t0 = clock.now_raw()
        for _ in range(FIBER_SPAWN_ITERS):
            _ = exec.spawn_fiber(_noop_fiber_entry, cnt_ptr)
            exec.run_until_idle()
        var t1 = clock.now_raw()
        allocs = spy.count()
        total_ns = clock.elapsed_ns(t0, t1)
        _ = exec^

    _keep_u64(ran_count)
    return (Float64(total_ns) / Float64(FIBER_SPAWN_ITERS), allocs)


# ===-----------------------------------------------------------------------===#
# 9. Idle Connection Memory Footprint (< 512 B/conn)
# ===-----------------------------------------------------------------------===#


def _measure_idle_conn_bytes() -> Int:
    """Computes per-idle-connection state bytes (`TcpStream + FdSlot + IntrusiveOpHeader`).
    """
    return (
        size_of[TcpStream[Int32]]()
        + size_of[FdSlot]()
        + size_of[IntrusiveOpHeader]()
    )


# ===-----------------------------------------------------------------------===#
# Main Runner & Budget Verification
# ===-----------------------------------------------------------------------===#


def _warmup_cpu(clock: CalibratedClock):
    """Warms P-core DVFS frequency and one-time runtime init (NEVER subtracted).
    """
    var acc: UInt64 = 0
    for i in range(MEASURE_ITERS):
        acc ^= UInt64(i)
        _keep_u64(acc)
    _keep_u64(acc ^ clock.now_raw())


def main() raises:
    comptime if CompilationTarget.is_macos():
        _ = set_current_thread_qos(QOS_CLASS_USER_INITIATED)
    elif CompilationTarget.is_linux():
        _ = set_current_thread_affinity(0)

    var clock = CalibratedClock()
    var spy = _AllocSpy()
    _warmup_cpu(clock)

    var r_clock = _bench_clock(clock, spy)
    var r_l0 = _bench_l0_opstate(clock, spy)
    var r_slab = _bench_slab_alloc_free(clock, spy)
    var r_wheel = _bench_wheel_insert_cancel(clock, spy)
    var r_lifo = _bench_shard_lifo(clock, spy)
    var r_spsc = _bench_rigtorp_spsc_suite(clock, spy)
    var r_hb = _bench_heartbeat_suite(clock, spy)
    var r_rt_rtt = _bench_runtime_compute_rtt(clock, spy)
    var r_fiber = _bench_fiber_switch(clock, spy)
    var r_fspawn = _bench_fiber_spawn_recycle(clock, spy)
    var idle_conn_bytes = _measure_idle_conn_bytes()

    var spsc_1t_m = 1000.0 / r_spsc[0] if r_spsc[0] > 0.0 else 0.0
    var spsc_2t_single_m = 1000.0 / r_spsc[1] if r_spsc[1] > 0.0 else 0.0
    var spsc_2t_batch_m = 1000.0 / r_spsc[2] if r_spsc[2] > 0.0 else 0.0
    var spsc_2t_batch64_m = 1000.0 / r_spsc[3] if r_spsc[3] > 0.0 else 0.0
    var spsc_one_way_ns = r_spsc[4] / 2.0
    var hb_speedup = r_hb[1] / r_hb[3] if r_hb[3] > 0.0 else 0.0
    var hb_1t_ratio = r_hb[2] / r_hb[1] if r_hb[1] > 0.0 else 0.0

    var total_allocs = (
        r_clock[3]
        + r_l0[2]
        + r_slab[2]
        + r_wheel[2]
        + r_lifo[1]
        + r_spsc[5]
        + r_hb[5]
        + r_rt_rtt[1]
        + r_fiber[1]
        + r_fspawn[1]
    )

    print("=== Perno Honest Microbenchmark Suite (-O3, Raw Timings) ===")
    print(
        "alloc_spy_active:",
        spy.active,
        "| fiber_asm_oracle:",
        use_asm_oracle(),
        "| loop_overhead_subtraction: DISABLED (100% raw)",
    )
    print(
        t"1a. CalibratedClock.now_ns (inlined OOO)    : {r_clock[0]} ns/op"
        t" (allocs={r_clock[3]})"
    )
    print(t"1b. CalibratedClock.now_ns (noinline)       : {r_clock[1]} ns/op")
    print(t"1c. CalibratedClock.now_ns (serialized ISB) : {r_clock[2]} ns/op")
    print(
        t"2a. L0 OpState static fused (Just|Then)     : {r_l0[0]} ns/op"
        t" (allocs={r_l0[2]})"
    )
    print(t"2b. L0 OpState dynamic (LetVal+Pin+2xHdrCB) : {r_l0[1]} ns/op")
    print(
        t"3a. SlabAllocator local alloc+free (raw)    : {r_slab[0]} ns/op"
        t" (allocs={r_slab[2]})"
    )
    print(t"3b. SlabAllocator Burst64 (free_class, raw) : {r_slab[1]} ns/op")
    print(
        t"4a. TimingWheel sweep insert+cancel (raw)   : {r_wheel[0]} ns/op"
        t" (allocs={r_wheel[2]})"
    )
    print(t"4b. TimingWheel RandL0-3 insert+cancel      : {r_wheel[1]} ns/op")
    print(
        t"5.  CoreShard spawn + LIFO dispatch (raw)   : {r_lifo[0]} ns/op"
        t" (allocs={r_lifo[1]})"
    )
    print(
        t"6a. RigtorpSpsc 1T escaped (real atomics)   : {r_spsc[0]} ns/op"
        t" ({spsc_1t_m} M/s, allocs={r_spsc[5]})"
    )
    print(
        t"6b. RigtorpSpsc 2T stream (single, CAP=256) : {r_spsc[1]} ns/op"
        t" ({spsc_2t_single_m} M/s)"
    )
    print(
        t"6c. RigtorpSpsc 2T stream (B=16, CAP=1024)  : {r_spsc[2]} ns/op"
        t" ({spsc_2t_batch_m} M/s)"
    )
    print(
        t"6d. RigtorpSpsc 2T stream (B=64, CAP=1024)  : {r_spsc[3]} ns/op"
        t" ({spsc_2t_batch64_m} M/s)"
    )
    print(
        t"6e. RigtorpSpsc 2T cross-core RTT           : {r_spsc[4]} ns RTT"
        t" ({spsc_one_way_ns} ns 1-way)"
    )
    print(
        t"7a. Heartbeat join_pure unpromoted (raw)    : {r_hb[0]} ns/op"
        t" (allocs={r_hb[5]})"
    )
    print(
        t"7b. Heartbeat join_recurse Tree-Sum ({HB_TREE_N}) : seq={r_hb[1]} ms"
        t" | 1T={r_hb[2]} ms ({hb_1t_ratio}x) | {r_hb[4]}T={r_hb[3]} ms"
        t" ({hb_speedup}x speedup)"
    )
    print(
        t"7c. Runtime.compute() short-task RTT        : {r_rt_rtt[0]} us/call"
        t" (allocs={r_rt_rtt[1]})"
    )
    print(
        t"8a. FiberContext switch                     : {r_fiber[0]} ns/switch"
        t" (allocs={r_fiber[1]})"
    )
    print(
        t"8b. FiberExecutor spawn+run+recycle (20K)   : {r_fspawn[0]} ns/fiber"
        t" (allocs={r_fspawn[1]})"
    )
    print(
        t"9.  Idle connection footprint               :"
        t" {idle_conn_bytes} B/conn (budget < 512 B)"
        t" [TcpStream={size_of[TcpStream[Int32]]()}B,"
        t" FdSlot={size_of[FdSlot]()}B, Header={size_of[IntrusiveOpHeader]()}B]"
    )
    print(
        t"10. Hot-path alloc_spy count                : {total_allocs} (budget"
        t" == 0)"
    )

    if spy.active and total_allocs != 0:
        raise Error(
            t"Microbenchmark FAILED: non-zero hot-path alloc_spy count"
            t" ({total_allocs})"
        )
    if idle_conn_bytes >= 512:
        raise Error(
            t"Microbenchmark FAILED: idle conn footprint {idle_conn_bytes} >="
            t" 512 B"
        )
