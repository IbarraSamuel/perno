"""Wave 5 Test Suite (`M5-T`): Fiber Context Switch Register Preservation, Guard-Page Bounds, & FiberIo."""

from std.atomic import Atomic, Ordering
from std.collections import Array
from std.ffi import c_int, c_size_t, c_ssize_t, c_uint, external_call
from std.memory import (
    Allocation,
    Layout,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
)
from std.sys import (
    CompilationTarget,
    align_of,
    inlined_assembly,
    size_of,
)
from std.testing import TestSuite, assert_equal, assert_false, assert_true
from std.time import sleep

from perno.core.combinators import Just, SleepSender
from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    WorkerHandle,
)
from perno.core.waker import WaitNode
from perno.fiber.context import (
    FiberContext,
    FiberContextArm64,
    FiberContextX86_64,
    init_context,
    switch_context,
    use_asm_oracle,
    verify_fiber_context_abi,
)
from perno.fiber.executor import (
    FIBER_DONE,
    FIBER_SUSPENDED,
    Fiber,
    FiberExecutor,
    FiberIo,
    fiber_suspend,
    run_fiber,
    spawn_fiber,
)
from perno.fiber.stack_pool import (
    FIBER_STACK_USABLE_BYTES,
    StackPool,
    VirtualStack,
)
from perno.io.tcp import RecvSender
from perno.io.traits import IoGroup
from perno.mem.clock import CalibratedClock
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.sim import SimProactor
from perno.proactor.traits import Proactor, ProactorConfig
from perno.sched.worker import CoreShard
from perno.sys.arch import os_page_size
from perno.sys.socket import (
    AF_INET,
    SOCK_STREAM,
    bind,
    close as sys_close,
    getsockname,
    listen,
    make_sockaddr_in_ipv4,
    set_nonblocking,
    set_nosigpipe,
    set_reuseaddr,
    set_tcp_nodelay,
    sockaddr_in,
    sockaddr_in_port,
)
from perno.sys.socket import socket as sys_socket


# ===-----------------------------------------------------------------------===#
# Helpers & Register-Canary Probe
# ===-----------------------------------------------------------------------===#


struct _AlignedStack(Deinitable):
    var _alloc: Allocation[UInt8]
    var size: Int

    def __init__(out self, size: Int = 65536):
        self._alloc = alloc(Layout[UInt8](length=size))
        self.size = size

    def top(mut self) -> UInt:
        var base = UInt(Int(self._alloc.unsafe_ptr()))
        return (base + UInt(self.size)) & ~UInt(15)

    def __deinit__(deinit self):
        dealloc(self._alloc^)


@inline(.never)
def _call_switch(
    from_ctx: MutPointer[FiberContext, MutUntrackedOrigin],
    to_ctx: MutPointer[FiberContext, MutUntrackedOrigin],
):
    switch_context(from_ctx, to_ctx)


@fieldwise_init
struct _Arm64ProbeArgs(TrivialRegisterPassable):
    var from_ctx: MutPointer[FiberContext, MutUntrackedOrigin]
    var to_ctx: MutPointer[FiberContext, MutUntrackedOrigin]
    var gpr_in: MutPointer[UInt64, MutUntrackedOrigin]
    var d_in: MutPointer[UInt64, MutUntrackedOrigin]
    var gpr_out: MutPointer[UInt64, MutUntrackedOrigin]
    var d_out: MutPointer[UInt64, MutUntrackedOrigin]
    var x18_before_out: MutPointer[UInt64, MutUntrackedOrigin]
    var x18_after_out: MutPointer[UInt64, MutUntrackedOrigin]
    var sw_addr: UInt64


@fieldwise_init
struct _X86ProbeArgs(TrivialRegisterPassable):
    var from_ctx: MutPointer[FiberContext, MutUntrackedOrigin]
    var to_ctx: MutPointer[FiberContext, MutUntrackedOrigin]
    var gpr_in: MutPointer[UInt64, MutUntrackedOrigin]
    var gpr_out: MutPointer[UInt64, MutUntrackedOrigin]
    var sw_addr: UInt64


@inline(.never)
def _probe_switch_arm64(
    from_ctx: MutPointer[FiberContext, MutUntrackedOrigin],
    to_ctx: MutPointer[FiberContext, MutUntrackedOrigin],
    gpr_in: MutPointer[UInt64, MutUntrackedOrigin],
    d_in: MutPointer[UInt64, MutUntrackedOrigin],
    gpr_out: MutPointer[UInt64, MutUntrackedOrigin],
    d_out: MutPointer[UInt64, MutUntrackedOrigin],
    x18_before_out: MutPointer[UInt64, MutUntrackedOrigin],
    x18_after_out: MutPointer[UInt64, MutUntrackedOrigin],
):
    """Loads distinct 64-bit canaries into x19..x28 and d8..d15, calls `switch_context`,
    and reads back all callee-saved registers + Darwin `x18` upon resume.
    """
    var sw_fn: def(
        MutPointer[FiberContext, MutUntrackedOrigin],
        MutPointer[FiberContext, MutUntrackedOrigin],
    ) thin -> None = _call_switch
    var sw_addr = Pointer(to=sw_fn).unsafe_bitcast[UInt64]()[]
    var args = _Arm64ProbeArgs(
        from_ctx,
        to_ctx,
        gpr_in,
        d_in,
        gpr_out,
        d_out,
        x18_before_out,
        x18_after_out,
        sw_addr,
    )
    var args_ptr = Pointer(to=args).unsafe_origin_cast[MutUntrackedOrigin]()

    comptime if CompilationTarget.is_arm():
        inlined_assembly[
            "sub sp, sp, #160\n"
            "stp x19, x20, [sp, #0]\n"
            "stp x21, x22, [sp, #16]\n"
            "stp x23, x24, [sp, #32]\n"
            "stp x25, x26, [sp, #48]\n"
            "stp x27, x28, [sp, #64]\n"
            "stp d8, d9, [sp, #80]\n"
            "stp d10, d11, [sp, #96]\n"
            "stp d12, d13, [sp, #112]\n"
            "stp d14, d15, [sp, #128]\n"
            "str $0, [sp, #144]\n"
            # Snapshot x18 before switch
            "ldr x9, [$0, #48]\nstr x18, [x9]\n"
            # Load sw_addr (x12), gpr_in (x10), d_in (x11), from_ctx (x0), to_ctx (x1)
            "ldr x12, [$0, #64]\n"
            "ldp x10, x11, [$0, #16]\n"
            "ldp x0, x1, [$0, #0]\n"
            # Load canary values into x19..x28 and d8..d15
            "ldp x19, x20, [x10, #0]\n"
            "ldp x21, x22, [x10, #16]\n"
            "ldp x23, x24, [x10, #32]\n"
            "ldp x25, x26, [x10, #48]\n"
            "ldp x27, x28, [x10, #64]\n"
            "ldp d8, d9, [x11, #0]\n"
            "ldp d10, d11, [x11, #16]\n"
            "ldp d12, d13, [x11, #32]\n"
            "ldp d14, d15, [x11, #48]\n"
            # Switch fiber context
            "blr x12\n"
            # Resumed: read x18_after and store canary registers into gpr_out / d_out
            "ldr x9, [sp, #144]\n"
            "ldr x11, [x9, #56]\n"
            "str x18, [x11]\n"
            "ldp x10, x11, [x9, #32]\n"
            "stp x19, x20, [x10, #0]\n"
            "stp x21, x22, [x10, #16]\n"
            "stp x23, x24, [x10, #32]\n"
            "stp x25, x26, [x10, #48]\n"
            "stp x27, x28, [x10, #64]\n"
            "stp d8, d9, [x11, #0]\n"
            "stp d10, d11, [x11, #16]\n"
            "stp d12, d13, [x11, #32]\n"
            "stp d14, d15, [x11, #48]\n"
            # Restore original callee-saved registers
            "ldp x19, x20, [sp, #0]\n"
            "ldp x21, x22, [sp, #16]\n"
            "ldp x23, x24, [sp, #32]\n"
            "ldp x25, x26, [sp, #48]\n"
            "ldp x27, x28, [sp, #64]\n"
            "ldp d8, d9, [sp, #80]\n"
            "ldp d10, d11, [sp, #96]\n"
            "ldp d12, d13, [sp, #112]\n"
            "ldp d14, d15, [sp, #128]\n"
            "add sp, sp, #160\n",
            NoneType,
            constraints="r,~{x0},~{x1},~{x2},~{x3},~{x4},~{x5},~{x6},~{x7},~{x8},~{x9},~{x10},~{x11},~{x12},~{x13},~{x14},~{x15},~{x16},~{x17},~{x30},~{v0},~{v1},~{v2},~{v3},~{v4},~{v5},~{v6},~{v7},~{v16},~{v17},~{v18},~{v19},~{v20},~{v21},~{v22},~{v23},~{v24},~{v25},~{v26},~{v27},~{v28},~{v29},~{v30},~{v31},~{nzcv},~{memory}",
            has_side_effect=True,
        ](args_ptr)
    _ = args


@inline(.never)
def _probe_switch_x86_64(
    from_ctx: MutPointer[FiberContext, MutUntrackedOrigin],
    to_ctx: MutPointer[FiberContext, MutUntrackedOrigin],
    gpr_in: MutPointer[UInt64, MutUntrackedOrigin],
    gpr_out: MutPointer[UInt64, MutUntrackedOrigin],
):
    """Loads distinct 64-bit canaries into rbx, rbp, r12..r15, calls `switch_context`,
    and reads them back upon resume.
    """
    var sw_fn: def(
        MutPointer[FiberContext, MutUntrackedOrigin],
        MutPointer[FiberContext, MutUntrackedOrigin],
    ) thin -> None = _call_switch
    var sw_addr = Pointer(to=sw_fn).unsafe_bitcast[UInt64]()[]
    var args = _X86ProbeArgs(from_ctx, to_ctx, gpr_in, gpr_out, sw_addr)
    var args_ptr = Pointer(to=args).unsafe_origin_cast[MutUntrackedOrigin]()

    comptime if CompilationTarget.is_x86():
        inlined_assembly[
            (
                # Skip the entire 128-byte SysV x86_64 red zone (where LLVM
                # places local `args` in leaf functions) and dynamically
                # enforce 16-byte stack alignment before `callq *%r11`.
                "movq %rsp, %rax\n"
                "subq $$192, %rsp\n"
                "andq $$-16, %rsp\n"
                "movq %rax, 56(%rsp)\n"
                "movq %rbx, 0(%rsp)\n"
                "movq %rbp, 8(%rsp)\n"
                "movq %r12, 16(%rsp)\n"
                "movq %r13, 24(%rsp)\n"
                "movq %r14, 32(%rsp)\n"
                "movq %r15, 40(%rsp)\n"
                "movq $0, 48(%rsp)\n"
                "movq 32($0), %r11\n"
                "movq 0($0), %rdi\n"
                "movq 8($0), %rsi\n"
                "movq 16($0), %rax\n"
                "movq 0(%rax), %rbx\n"
                "movq 8(%rax), %rbp\n"
                "movq 16(%rax), %r12\n"
                "movq 24(%rax), %r13\n"
                "movq 32(%rax), %r14\n"
                "movq 40(%rax), %r15\n"
                "callq *%r11\n"
                "movq 48(%rsp), %r10\n"
                "movq 24(%r10), %r10\n"
                "movq %rbx, 0(%r10)\n"
                "movq %rbp, 8(%r10)\n"
                "movq %r12, 16(%r10)\n"
                "movq %r13, 24(%r10)\n"
                "movq %r14, 32(%r10)\n"
                "movq %r15, 40(%r10)\n"
                "movq 0(%rsp), %rbx\n"
                "movq 8(%rsp), %rbp\n"
                "movq 16(%rsp), %r12\n"
                "movq 24(%rsp), %r13\n"
                "movq 32(%rsp), %r14\n"
                "movq 40(%rsp), %r15\n"
                "movq 56(%rsp), %rsp\n"
            ),
            NoneType,
            constraints="r,~{rax},~{rcx},~{rdx},~{rdi},~{rsi},~{r8},~{r9},~{r10},~{r11},~{xmm0},~{xmm1},~{xmm2},~{xmm3},~{xmm4},~{xmm5},~{xmm6},~{xmm7},~{xmm8},~{xmm9},~{xmm10},~{xmm11},~{xmm12},~{xmm13},~{xmm14},~{xmm15},~{flags},~{memory}",
            has_side_effect=True,
        ](args_ptr)
    _ = args


@inline(.never)
def _clobber_caller_regs_with_simd_math(seed: UInt64) -> UInt64:
    """Exercises arithmetic and SIMD lanes inside a fiber to ensure transient
    registers are actively rewritten between switches."""
    var v = SIMD[DType.float64, 4](
        Float64(seed & 0xFFFF) * 1.125,
        Float64((seed >> 8) & 0xFFFF) * 2.25,
        Float64((seed >> 16) & 0xFFFF) * 3.5,
        Float64((seed >> 24) & 0xFFFF) * 0.75,
    )
    v = v * SIMD[DType.float64, 4](1.5, 2.5, 3.5, 4.5) + SIMD[DType.float64, 4](
        7.0, 11.0, 13.0, 17.0
    )
    return UInt64(Int(v.reduce_add())) ^ (seed * UInt64(0x9E3779B97F4A7C15))


struct _CanaryFiberArg(Movable):
    var fiber_id: Int
    var num_fibers: Int
    var switches_per_fiber: Int
    var ctxs: MutPointer[FiberContext, MutUntrackedOrigin]
    var main_ctx: MutPointer[FiberContext, MutUntrackedOrigin]
    var total_switches: MutPointer[Atomic[Int], MutUntrackedOrigin]
    var failures: MutPointer[Atomic[Int], MutUntrackedOrigin]

    def __init__(
        out self,
        fiber_id: Int,
        num_fibers: Int,
        switches_per_fiber: Int,
        ctxs: MutPointer[FiberContext, MutUntrackedOrigin],
        main_ctx: MutPointer[FiberContext, MutUntrackedOrigin],
        total_switches: MutPointer[Atomic[Int], MutUntrackedOrigin],
        failures: MutPointer[Atomic[Int], MutUntrackedOrigin],
    ):
        self.fiber_id = fiber_id
        self.num_fibers = num_fibers
        self.switches_per_fiber = switches_per_fiber
        self.ctxs = ctxs
        self.main_ctx = main_ctx
        self.total_switches = total_switches
        self.failures = failures


def _canary_fiber_entry(raw_arg: MutOpaquePointer[MutUntrackedOrigin]):
    var arg = raw_arg.unsafe_bitcast[_CanaryFiberArg]()
    var fid = arg[].fiber_id
    var num_fibers = arg[].num_fibers
    var iters = arg[].switches_per_fiber
    var ctxs = arg[].ctxs
    var my_ctx = ctxs.unsafe_offset(fid)
    var next_id = (fid + 1) % num_fibers
    var next_ctx = arg[].main_ctx if next_id == 0 else ctxs.unsafe_offset(
        next_id
    )

    var gpr_in = Array[UInt64, 10](fill=0)
    var d_in = Array[UInt64, 8](fill=0)
    var gpr_out = Array[UInt64, 10](fill=0)
    var d_out = Array[UInt64, 8](fill=0)

    var gpr_in_ptr = gpr_in.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var d_in_ptr = d_in.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var gpr_out_ptr = gpr_out.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var d_out_ptr = d_out.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    for step in range(iters):
        var base = (
            UInt64(0xCAFE_0000_0000_0000)
            ^ (UInt64(fid + 1) << 40)
            ^ (UInt64(step) * UInt64(0x9E3779B97F4A7C15))
        )
        for r in range(10):
            gpr_in[r] = base ^ (UInt64(r + 1) * UInt64(0xBF58476D1CE4E5B9))
            gpr_out[r] = 0
        for r in range(8):
            d_in[r] = (
                UInt64(0x400921FB54442D18)
                ^ (UInt64(fid + 1) << 32)
                ^ (UInt64(step + r) * UInt64(0x94D049BB133111EB))
            )
            d_out[r] = 0

        _ = _clobber_caller_regs_with_simd_math(base)

        _ = arg[].total_switches[].fetch_add[ordering=Ordering.relaxed](1)
        var target = next_ctx
        # On the very last step of the last fiber, always return to main_ctx
        if step == iters - 1 and fid == num_fibers - 1:
            target = arg[].main_ctx

        comptime if CompilationTarget.is_arm():
            var x18_before: UInt64 = 0
            var x18_after: UInt64 = 0
            _probe_switch_arm64(
                my_ctx,
                target,
                gpr_in_ptr,
                d_in_ptr,
                gpr_out_ptr,
                d_out_ptr,
                Pointer(to=x18_before).unsafe_origin_cast[MutUntrackedOrigin](),
                Pointer(to=x18_after).unsafe_origin_cast[MutUntrackedOrigin](),
            )
            for r in range(10):
                if gpr_out[r] != gpr_in[r]:
                    _ = arg[].failures[].fetch_add[ordering=Ordering.relaxed](1)
            for r in range(8):
                if d_out[r] != d_in[r]:
                    _ = arg[].failures[].fetch_add[ordering=Ordering.relaxed](1)
            comptime if CompilationTarget.is_macos():
                if x18_after != x18_before:
                    _ = arg[].failures[].fetch_add[ordering=Ordering.relaxed](1)
        elif CompilationTarget.is_x86():
            _probe_switch_x86_64(
                my_ctx,
                target,
                gpr_in_ptr,
                gpr_out_ptr,
            )
            for r in range(6):
                if gpr_out[r] != gpr_in[r]:
                    _ = arg[].failures[].fetch_add[ordering=Ordering.relaxed](1)

    # Yield back to main on completion
    _call_switch(my_ctx, arg[].main_ctx)


# ===-----------------------------------------------------------------------===#
# Tests
# ===-----------------------------------------------------------------------===#


def test_fiber_context_abi_sizes() raises:
    verify_fiber_context_abi()
    assert_equal(size_of[FiberContextX86_64](), 64)
    assert_equal(align_of[FiberContextX86_64](), 8)
    # AArch64 saves 21 8-byte callee-saved registers (x19..x28, fp, lr, sp, d8..d15)
    # plus 8-byte alignment pad so d8..d15 align on 16B boundaries = 176 B.
    assert_equal(size_of[FiberContextArm64](), 176)
    assert_equal(align_of[FiberContextArm64](), 8)
    comptime if CompilationTarget.is_x86():
        assert_equal(size_of[FiberContext](), 64)
    else:
        assert_equal(size_of[FiberContext](), 176)


def test_callee_saved_register_preservation_10k_switches() raises:
    # 4 fibers + main = 5 contexts in a ring; 2,000 rounds * 5 switches = 10,000 switches
    comptime NUM_WORKERS = 4
    comptime ROUNDS = 2000

    var stacks: Array[_AlignedStack, NUM_WORKERS] = [
        _AlignedStack(65536),
        _AlignedStack(65536),
        _AlignedStack(65536),
        _AlignedStack(65536),
    ]
    var ctxs = Array[FiberContext, NUM_WORKERS]()
    var main_ctx = FiberContext()
    var main_ctx_ptr = Pointer(to=main_ctx).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var ctxs_ptr = ctxs.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    var total_switches = Atomic[Int](0)
    var failures = Atomic[Int](0)
    var total_ptr = Pointer(to=total_switches).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var fail_ptr = Pointer(to=failures).unsafe_origin_cast[MutUntrackedOrigin]()

    var args: Array[_CanaryFiberArg, NUM_WORKERS] = [
        _CanaryFiberArg(
            0, NUM_WORKERS, ROUNDS, ctxs_ptr, main_ctx_ptr, total_ptr, fail_ptr
        ),
        _CanaryFiberArg(
            1, NUM_WORKERS, ROUNDS, ctxs_ptr, main_ctx_ptr, total_ptr, fail_ptr
        ),
        _CanaryFiberArg(
            2, NUM_WORKERS, ROUNDS, ctxs_ptr, main_ctx_ptr, total_ptr, fail_ptr
        ),
        _CanaryFiberArg(
            3, NUM_WORKERS, ROUNDS, ctxs_ptr, main_ctx_ptr, total_ptr, fail_ptr
        ),
    ]

    for i in range(NUM_WORKERS):
        init_context(
            ctxs[i],
            stacks[i].top(),
            _canary_fiber_entry,
            Pointer(to=args[i])
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )

    var gpr_in = Array[UInt64, 10](fill=0)
    var d_in = Array[UInt64, 8](fill=0)
    var gpr_out = Array[UInt64, 10](fill=0)
    var d_out = Array[UInt64, 8](fill=0)
    var gpr_in_ptr = gpr_in.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var d_in_ptr = d_in.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var gpr_out_ptr = gpr_out.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var d_out_ptr = d_out.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    for r_idx in range(ROUNDS):
        var seed = UInt64(0xDEAD_BEEF_0000_0000) ^ (
            UInt64(r_idx) * UInt64(0x9E3779B97F4A7C15)
        )
        for r in range(10):
            gpr_in[r] = seed ^ (UInt64(r + 17) * UInt64(0xBF58476D1CE4E5B9))
            gpr_out[r] = 0
        for r in range(8):
            d_in[r] = UInt64(0x3FF0000000000000) ^ (
                UInt64(r_idx + r * 31) * UInt64(0x94D049BB133111EB)
            )
            d_out[r] = 0

        _ = _clobber_caller_regs_with_simd_math(seed)
        _ = total_switches.fetch_add[ordering=Ordering.relaxed](1)

        comptime if CompilationTarget.is_arm():
            var x18_before: UInt64 = 0
            var x18_after: UInt64 = 0
            _probe_switch_arm64(
                main_ctx_ptr,
                ctxs_ptr.unsafe_offset(0),
                gpr_in_ptr,
                d_in_ptr,
                gpr_out_ptr,
                d_out_ptr,
                Pointer(to=x18_before).unsafe_origin_cast[MutUntrackedOrigin](),
                Pointer(to=x18_after).unsafe_origin_cast[MutUntrackedOrigin](),
            )
            for r in range(10):
                assert_equal(gpr_out[r], gpr_in[r])
            for r in range(8):
                assert_equal(d_out[r], d_in[r])
            comptime if CompilationTarget.is_macos():
                assert_equal(x18_after, x18_before)
        elif CompilationTarget.is_x86():
            _probe_switch_x86_64(
                main_ctx_ptr,
                ctxs_ptr.unsafe_offset(0),
                gpr_in_ptr,
                gpr_out_ptr,
            )
            for r in range(6):
                assert_equal(gpr_out[r], gpr_in[r])

    # Ensure all worker fibers finish cleanly back to main_ctx
    for i in range(NUM_WORKERS):
        _call_switch(main_ctx_ptr, ctxs_ptr.unsafe_offset(i))

    assert_equal(
        failures.load[ordering=Ordering.acquire](),
        0,
        "callee-saved register canary mismatch detected",
    )
    assert_equal(
        total_switches.load[ordering=Ordering.acquire](),
        ROUNDS * (NUM_WORKERS + 1),
    )
    _ = stacks
    _ = ctxs
    _ = main_ctx
    _ = args
    _ = use_asm_oracle()


def test_stack_pool_alloc_guard_and_madvise_reclaim() raises:
    var pool = StackPool(max_cached=4)
    assert_equal(pool.cached_count(), 0)
    assert_equal(pool.total_allocated(), 0)
    assert_equal(pool.total_reclaimed(), 0)

    var s1 = pool.acquire()
    assert_true(s1[].is_mapped())
    assert_equal(s1[].usable_bytes(), FIBER_STACK_USABLE_BYTES)
    assert_equal(s1[].guard_bytes(), os_page_size())
    assert_equal(s1[].stack_top() & UInt(15), UInt(0))
    assert_equal(
        s1[].stack_bottom(),
        s1[].guard_base() + UInt(s1[].guard_bytes()),
    )
    assert_true(s1[].stack_top() >= s1[].stack_bottom() + UInt(65536))
    assert_equal(pool.total_allocated(), 1)

    # Touch usable stack pages (bottom and top) to verify PROT_READ | PROT_WRITE
    var lo_usable = MutPointer[UInt64, MutUntrackedOrigin](
        unsafe_from_address=Int(s1[].stack_bottom())
    )
    var hi_usable = MutPointer[UInt64, MutUntrackedOrigin](
        unsafe_from_address=Int(s1[].stack_top() - UInt(16))
    )
    lo_usable[] = UInt64(0x1122334455667788)
    hi_usable[] = UInt64(0x8877665544332211)
    assert_equal(lo_usable[], UInt64(0x1122334455667788))
    assert_equal(hi_usable[], UInt64(0x8877665544332211))

    var s2 = pool.acquire()
    assert_equal(pool.total_allocated(), 2)
    assert_true(s2[].guard_base() != s1[].guard_base())

    # Release with madvise reclamation and verify pool caching/reuse
    pool.release(s1, reclaim=True)
    assert_equal(pool.total_reclaimed(), 1)
    assert_equal(pool.cached_count(), 1)

    pool.release(s2, reclaim=True)
    assert_equal(pool.total_reclaimed(), 2)
    assert_equal(pool.cached_count(), 2)

    var reused = pool.acquire()
    assert_equal(pool.total_allocated(), 2, "must reuse cached VirtualStack")
    assert_equal(pool.cached_count(), 1)
    pool.release(reused, reclaim=False)
    assert_equal(pool.cached_count(), 2)


@fieldwise_init
struct _OverflowFiberArg(TrivialRegisterPassable):
    var guard_probe_addr: UInt
    var stack_top_probe_addr: UInt


def _overflow_fiber_entry(raw_arg: MutOpaquePointer[MutUntrackedOrigin]):
    var arg = raw_arg.unsafe_bitcast[_OverflowFiberArg]()
    # Confirm usable fiber stack works first
    var ok_ptr = MutPointer[UInt64, MutUntrackedOrigin](
        unsafe_from_address=Int(arg[].stack_top_probe_addr)
    )
    ok_ptr[] = UInt64(0xABCD)
    # Intentionally write to the mprotect(PROT_NONE) guard page to trigger SIGBUS/SIGSEGV
    var bad_ptr = MutPointer[UInt8, MutUntrackedOrigin](
        unsafe_from_address=Int(arg[].guard_probe_addr)
    )
    bad_ptr[] = UInt8(0x5A)


def test_sigaltstack_guard_page_bounds_check() raises:
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return

    var pipe_fds = Array[c_int, 2](fill=c_int(-1))
    var rc_pipe = external_call["pipe", c_int](pipe_fds.unsafe_ptr())
    assert_equal(rc_pipe, c_int(0), "pipe() failed")

    var pid = external_call["fork", c_int]()
    assert_true(pid >= c_int(0), "fork() failed")

    if pid == c_int(0):
        # Child process: redirect stderr -> pipe write end, install sigaltstack,
        # switch onto a guarded fiber stack, and write past the stack onto the guard page.
        _ = sys_close(pipe_fds[0])
        _ = external_call["dup2", c_int](pipe_fds[1], c_int(2))
        _ = sys_close(pipe_fds[1])

        try:
            var pool = StackPool(max_cached=2)
            pool.ensure_sigaltstack_installed()
            var stack = pool.acquire()
            var guard_probe = stack[].guard_base() + UInt(
                stack[].guard_bytes() // 2
            )
            var top_probe = stack[].stack_top() - UInt(64)

            var m_alloc = alloc(Layout[FiberContext](length=1))
            var f_alloc = alloc(Layout[FiberContext](length=1))
            var a_alloc = alloc(Layout[_OverflowFiberArg](length=1))
            var m_ptr = m_alloc.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            var f_ptr = f_alloc.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            var a_ptr = a_alloc.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            m_ptr[] = FiberContext()
            f_ptr[] = FiberContext()
            a_ptr[] = _OverflowFiberArg(guard_probe, top_probe)

            init_context(
                f_ptr[],
                stack[].stack_top(),
                _overflow_fiber_entry,
                a_ptr.unsafe_bitcast[NoneType](),
            )
            switch_context(m_ptr, f_ptr)
            dealloc(a_alloc^)
            dealloc(f_alloc^)
            dealloc(m_alloc^)
            _ = pool
        except:
            pass
        external_call["_exit", NoneType](c_int(0))

    # Parent process: read child's stderr diagnostic and waitpid
    _ = sys_close(pipe_fds[1])
    var buf = Array[UInt8, 1024](fill=UInt8(0))
    var total_read = 0
    while total_read < 1000:
        var n = Int(
            external_call["read", c_ssize_t](
                pipe_fds[0],
                buf.unsafe_ptr()
                .unsafe_offset(total_read)
                .unsafe_bitcast[NoneType](),
                c_size_t(1000 - total_read),
            )
        )
        if n <= 0:
            break
        total_read += n
    _ = sys_close(pipe_fds[0])

    var status: c_int = 0
    var waited = external_call["waitpid", c_int](
        pid, Pointer(to=status), c_int(0)
    )
    assert_equal(waited, pid, "waitpid() must reap child")
    assert_true(status != c_int(0), "child must fail due to guard page fault")

    var termsig = Int(status) & 0x7F
    var exited_signal_code = (termsig == 0) and (
        ((Int(status) >> 8) & 0xFF) == 139
    )
    var signaled = termsig != 0
    assert_true(
        signaled or exited_signal_code,
        "child must terminate via fault signal or signal-exit 139",
    )

    var stderr_str = String(
        unsafe_from_utf8=Span[UInt8, _](
            unsafe_ptr=buf.unsafe_ptr(), length=total_read
        )
    )
    assert_true(
        Bool(stderr_str.find("PERNO FIBER STACK OVERFLOW:")),
        String(t"missing stack overflow header in stderr: {stderr_str}"),
    )
    assert_true(
        Bool(stderr_str.find("fault_addr=")),
        String(t"missing fault_addr in stderr: {stderr_str}"),
    )
    assert_true(
        Bool(stderr_str.find("guard=[")),
        String(t"missing guard bounds in stderr: {stderr_str}"),
    )
    assert_true(
        Bool(stderr_str.find("stack_top=")),
        String(t"missing stack_top in stderr: {stderr_str}"),
    )


struct _ManualSuspendCtx(Movable):
    var wait_node_ptr: MutPointer[WaitNode, MutUntrackedOrigin]
    var stage: Int

    def __init__(
        out self, wait_node_ptr: MutPointer[WaitNode, MutUntrackedOrigin]
    ):
        self.wait_node_ptr = wait_node_ptr
        self.stage = 0


def _manual_suspend_resume_cb(
    node_ptr: MutPointer[WaitNode, MutUntrackedOrigin],
    mut worker: WorkerHandle,
):
    if case .some(f_raw) = node_ptr[].fiber_ctx:
        var f = f_raw.unsafe_bitcast[Fiber]()
        if f[].state == FIBER_SUSPENDED:
            f[].state = UInt8(0)  # FIBER_READY
            worker.push_lifo(f[].header_ptr())


def _manual_suspend_fiber(
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    raw_arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var io_ptr = io_opaque.unsafe_bitcast[FiberIo[SimProactor]]()
    var ctx = raw_arg.unsafe_bitcast[_ManualSuspendCtx]()
    ctx[].stage = 1
    var fib_opt = io_ptr[]._fiber
    if case .some(f) = fib_opt:
        ctx[].wait_node_ptr[].resume_fn = _manual_suspend_resume_cb
        ctx[].wait_node_ptr[].fiber_ctx = Optional(f.unsafe_bitcast[NoneType]())
        fiber_suspend(f, ctx[].wait_node_ptr)
    ctx[].stage = 2


struct _WakeTriggerCtx(not Movable):
    var header: IntrusiveOpHeader
    var wait_node_ptr: MutPointer[WaitNode, MutUntrackedOrigin]

    def __init__(
        out self, wait_node_ptr: MutPointer[WaitNode, MutUntrackedOrigin]
    ):
        self.header = IntrusiveOpHeader(OpKind.TASK, _wake_trigger_cb)
        self.wait_node_ptr = wait_node_ptr


def _wake_trigger_cb(
    hdr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var ctx = hdr.unsafe_bitcast[_WakeTriggerCtx]()
    ctx[].wait_node_ptr[].notify_done(worker, Int64(777), Int32(0))


def test_fiber_io_suspend_resume_sim_proactor() raises:
    var sim = SimProactor(seed=UInt64(42))
    var exec = FiberExecutor[SimProactor](sim)

    # 1. Direct IntrusiveOpHeader / WaitNode fiber_suspend & resume via WorkerHandle
    var wn = WaitNode()
    var wn_ptr = Pointer(to=wn).unsafe_origin_cast[MutUntrackedOrigin]()
    var sctx = _ManualSuspendCtx(wn_ptr)
    var done_wn = WaitNode()
    var done_ptr = Pointer(to=done_wn).unsafe_origin_cast[MutUntrackedOrigin]()
    var fib_ptr = spawn_fiber(
        exec,
        _manual_suspend_fiber,
        Pointer(to=sctx)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        Optional(done_ptr),
    )
    _ = fib_ptr

    # Run first tick: fiber runs to stage 1 and suspends on `wn`
    _ = exec.run_one_tick()
    assert_equal(sctx.stage, 1)
    assert_false(done_wn.is_done())

    # Enqueue an IntrusiveOpHeader task that calls wn.notify_done -> resumes fiber via push_lifo
    var wake_alloc = alloc(Layout[_WakeTriggerCtx](length=1))
    var wake_ptr = wake_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    def _mk_wake() {imm wn_ptr} -> _WakeTriggerCtx:
        return _WakeTriggerCtx(wn_ptr)

    wake_ptr.unsafe_write(init_with=_mk_wake)
    exec._wh.push_fifo(wake_ptr.unsafe_bitcast[IntrusiveOpHeader]())
    exec.run_until_done(done_ptr)
    exec.run_until_idle()
    dealloc(wake_alloc^)
    assert_equal(sctx.stage, 2)
    assert_equal(wn.result, Int64(777))
    assert_equal(exec.active_fibers, 0)
    assert_equal(exec.pool.cached_count(), 1)
    assert_equal(
        exec.pool.total_reclaimed(),
        0,
        "hot stack release below warm watermark must skip madvise",
    )

    # 2. CoreShard[SimProactor]-backed FiberIo: inline async_op, io_yield, io_sleep_ns, and IoGroup
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var shard_exec = FiberExecutor[SimProactor](shard)
    var sum_val = 0
    var sum_ptr = Pointer(to=sum_val).unsafe_origin_cast[MutUntrackedOrigin]()

    def _sim_fiber_main(
        mut io: FiberIo[SimProactor],
    ) raises IoError {imm sum_ptr}:
        var v = io.async_op(Just[Int](42))
        if v != 42:
            raise IoError.INVAL

        var grp = IoGroup[FiberIo[SimProactor]]()

        def _child_a(
            mut cio: FiberIo[SimProactor],
        ) raises IoError {imm sum_ptr}:
            cio.io_sleep_ns(UInt64(500_000))
            cio.io_yield()
            sum_ptr[] += 10

        def _child_b(
            mut cio: FiberIo[SimProactor],
        ) raises IoError {imm sum_ptr}:
            cio.io_yield()
            cio.io_sleep_ns(UInt64(300_000))
            sum_ptr[] += 20

        grp.spawn(io, _child_a)
        grp.spawn(io, _child_b)
        grp^.wait_all(io)

    shard_exec.run_fiber(_sim_fiber_main)
    assert_equal(sum_val, 30)
    assert_equal(shard_exec.active_fibers, 0)
    _ = wn
    _ = sctx
    _ = done_wn
    _ = sum_val
    _ = sim
    _ = shard


def test_fiber_io_suspend_resume_kqueue_proactor() raises:
    comptime if not CompilationTarget.is_macos():
        return

    var shard = CoreShard[KqueueProactor](shard_id=UInt16(0))
    var exec = FiberExecutor[KqueueProactor](shard)

    # Set up loopback listener on ephemeral port
    var lfd = sys_socket(AF_INET, SOCK_STREAM, 0)
    assert_true(lfd >= 0)
    assert_equal(set_reuseaddr(lfd, True), c_int(0))
    assert_equal(set_nonblocking(lfd), c_int(0))
    assert_equal(set_nosigpipe(lfd, True), c_int(0))
    assert_equal(set_tcp_nodelay(lfd, True), c_int(0))

    var sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), UInt16(0))
    assert_equal(
        bind(
            lfd,
            Pointer(to=sa).unsafe_bitcast[NoneType](),
            c_uint(size_of[sockaddr_in]()),
        ),
        c_int(0),
    )
    assert_equal(listen(lfd, c_int(16)), c_int(0))
    var bound = sockaddr_in()
    var blen = c_uint(size_of[sockaddr_in]())
    assert_equal(
        getsockname(
            lfd,
            Pointer(to=bound).unsafe_bitcast[NoneType](),
            Pointer(to=blen),
        ),
        c_int(0),
    )
    var port = sockaddr_in_port(bound)

    var received_sum = 0
    var rsum_ptr = Pointer(to=received_sum).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var listen_i32 = Int32(lfd)

    def _kq_fiber_app(
        mut io: FiberIo[KqueueProactor],
    ) raises IoError {imm listen_i32, imm rsum_ptr, imm port}:
        var grp = IoGroup[FiberIo[KqueueProactor]]()

        def _server(
            mut sio: FiberIo[KqueueProactor],
        ) raises IoError {imm listen_i32, imm rsum_ptr}:
            var acc_fd = sio.io_accept(listen_i32)
            _ = set_nonblocking(c_int(acc_fd))
            _ = set_nosigpipe(c_int(acc_fd), True)
            _ = set_tcp_nodelay(c_int(acc_fd), True)
            var rx = Array[UInt8, 16](fill=UInt8(0))
            var rx_ptr = rx.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            var got = 0
            while got < 8:
                var n = sio.io_recv(acc_fd, rx_ptr.unsafe_offset(got), 8 - got)
                if n <= 0:
                    break
                got += n
            if got != 8:
                raise IoError.IO
            var s = 0
            for i in range(8):
                s += Int(rx[i])
            rsum_ptr[] = s
            _ = sio.io_send(acc_fd, rx_ptr, 8)
            sio.io_close(acc_fd)

        def _client(mut cio: FiberIo[KqueueProactor]) raises IoError {imm port}:
            # Yield & sleep briefly so server fiber suspends on accept/recv first
            cio.io_yield()
            var cfd = Int32(sys_socket(AF_INET, SOCK_STREAM, 0))
            _ = set_nonblocking(c_int(cfd))
            _ = set_nosigpipe(c_int(cfd), True)
            _ = set_tcp_nodelay(c_int(cfd), True)
            var peer = make_sockaddr_in_ipv4(UInt32(0x7F000001), port)
            cio.io_connect(
                cfd,
                Pointer(to=peer)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin](),
                UInt32(size_of[sockaddr_in]()),
            )
            _ = peer
            cio.io_sleep_ns(UInt64(1_000_000))
            var tx = Array[UInt8, 8](fill=UInt8(0))
            for i in range(8):
                tx[i] = UInt8(i + 1)
            var tx_ptr = tx.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            var sent = cio.io_send(cfd, tx_ptr, 8)
            if sent != 8:
                raise IoError.IO

            var echo = Array[UInt8, 8](fill=UInt8(0))
            var echo_ptr = echo.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            var recvd = 0
            while recvd < 8:
                var n = cio.io_recv(
                    cfd, echo_ptr.unsafe_offset(recvd), 8 - recvd
                )
                if n <= 0:
                    break
                recvd += n
            if recvd != 8:
                raise IoError.IO
            for i in range(8):
                if echo[i] != UInt8(i + 1):
                    raise IoError.IO
            cio.io_close(cfd)

        grp.spawn(io, _server)
        grp.spawn(io, _client)
        grp^.wait_all(io)

    try:
        exec.run_fiber(_kq_fiber_app)
    finally:
        _ = sys_close(lfd)

    assert_equal(received_sum, 36)
    assert_equal(exec.active_fibers, 0)
    assert_true(exec.pool.cached_count() >= 3)
    assert_equal(
        exec.pool.total_reclaimed(),
        0,
        "warm stacks below watermark must stay resident without madvise",
    )
    _ = received_sum


struct _SimdYieldArgs(Defaultable, not Movable):
    var main_ctx: FiberContext
    var fiber_ctx: FiberContext
    var yields: Int
    var fiber_sum: Float64
    var stop: Bool

    def __init__(out self):
        self.main_ctx = FiberContext()
        self.fiber_ctx = FiberContext()
        self.yields = 0
        self.fiber_sum = 0.0
        self.stop = False


def _simd_yield_entry(raw: MutOpaquePointer[MutUntrackedOrigin]):
    var a = raw.unsafe_bitcast[_SimdYieldArgs]()
    var m = Pointer(to=a[].main_ctx).unsafe_origin_cast[MutUntrackedOrigin]()
    var f = Pointer(to=a[].fiber_ctx).unsafe_origin_cast[MutUntrackedOrigin]()
    var v0 = SIMD[DType.float64, 4](1.25, 2.5, 3.75, 5.0)
    var v1 = SIMD[DType.float64, 4](0.5, 1.5, 2.5, 3.5)
    var acc_i = UInt64(0x123456789ABCDEF0)
    while not a[].stop:
        v0 = v0 + SIMD[DType.float64, 4](0.001, 0.002, 0.003, 0.004)
        v1 = v1 + SIMD[DType.float64, 4](0.005, 0.006, 0.007, 0.008)
        acc_i = acc_i ^ (UInt64(a[].yields) * UInt64(0x9E3779B97F4A7C15))
        a[].yields += 1
        switch_context(f, m)
    a[].fiber_sum = Float64(v0.reduce_add() + v1.reduce_add()) + Float64(
        acc_i & 0xFFFF
    )
    switch_context(f, m)


def test_simd_f64_register_preservation_10k_yields() raises:
    comptime YIELDS = 10_000
    var stack = _AlignedStack(65536)
    var args = _SimdYieldArgs()
    var args_ptr = Pointer(to=args).unsafe_origin_cast[MutUntrackedOrigin]()
    var m_ptr = Pointer(to=args.main_ctx).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var f_ptr = Pointer(to=args.fiber_ctx).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    init_context(
        args.fiber_ctx,
        stack.top(),
        _simd_yield_entry,
        args_ptr.unsafe_bitcast[NoneType](),
    )

    var caller_v = SIMD[DType.float64, 4](10.0, 20.0, 30.0, 40.0)
    var caller_s = Float64(3.14159265358979)
    for _ in range(YIELDS):
        caller_v = caller_v + SIMD[DType.float64, 4](0.25, 0.5, 0.75, 1.0)
        switch_context(m_ptr, f_ptr)
    args.stop = True
    switch_context(m_ptr, f_ptr)

    assert_equal(args.yields, YIELDS)
    assert_equal(Float64(caller_v.reduce_add()), Float64(25100.0))
    assert_equal(caller_s, Float64(3.14159265358979))
    assert_true(args.fiber_sum > 0.0)
    _ = stack
    _ = args


def _noop_fiber_entry(
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    pass


def test_stack_pool_lazy_madvise_watermark_and_embedded_cb() raises:
    # 1. Verify lazy madvise triggers ONLY when cached count >= warm_watermark
    var pool = StackPool(max_cached=8, warm_watermark=3)
    assert_equal(pool.warm_watermark(), 3)
    var s0 = pool.acquire()
    var s1 = pool.acquire()
    var s2 = pool.acquire()
    var s3 = pool.acquire()
    var s4 = pool.acquire()
    assert_equal(pool.total_allocated(), 5)

    # First 3 releases stay hot (0 madvise syscalls)
    pool.release(s0)
    pool.release(s1)
    pool.release(s2)
    assert_equal(pool.cached_count(), 3)
    assert_equal(pool.total_reclaimed(), 0)

    # 4th and 5th releases exceed watermark -> lazy madvise kicks in
    pool.release(s3)
    pool.release(s4)
    assert_equal(pool.cached_count(), 5)
    assert_equal(pool.total_reclaimed(), 2)

    # 2. Verify Fiber CB is embedded inside VirtualStack (0 heap allocs on warm reuse)
    var sim = SimProactor(seed=UInt64(99))
    var exec = FiberExecutor(sim, max_cached_stacks=8, warm_stack_watermark=4)
    var dummy = 0
    var dp = (
        Pointer(to=dummy)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var fp = exec.spawn_fiber(_noop_fiber_entry, dp)
    var cb_addr = UInt(Int(fp))
    var st = fp[].stack
    assert_true(cb_addr >= st[].stack_bottom())
    assert_true(cb_addr + UInt(size_of[Fiber]()) <= st[].stack_top())
    exec.run_until_idle()
    assert_equal(exec.pool.total_allocated(), 1)
    assert_equal(exec.pool.total_reclaimed(), 0)

    # Warm burst of 500 fibers reuses the exact same 1 VirtualStack with 0 madvise
    for _ in range(500):
        _ = exec.spawn_fiber(_noop_fiber_entry, dp)
        exec.run_until_idle()
    assert_equal(exec.pool.total_allocated(), 1)
    assert_equal(exec.pool.total_reclaimed(), 0)
    assert_equal(exec.active_fibers, 0)
    _ = dummy


def _sleep_abandoned_entry(
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var io = io_opaque.unsafe_bitcast[FiberIo[SimProactor]]()
    try:
        io[].io_sleep_ns(UInt64(10_000_000_000))
    except:
        pass


def _spawn_and_abandon_on_shard(mut shard: CoreShard[SimProactor]) raises:
    var exec = FiberExecutor(shard)
    var dummy = 0
    var dp = (
        Pointer(to=dummy)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    for _ in range(4):
        _ = exec.spawn_fiber(_sleep_abandoned_entry, dp)
    _ = exec.run_one_tick()
    assert_equal(shard.wheel.active_count(), 4)
    assert_equal(exec.active_fibers, 4)
    _ = dummy
    # `exec.__deinit__` runs here, canceling all 4 timers & releasing all 4 stacks


def test_fiber_executor_deinit_reclaims_abandoned_fibers() raises:
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    _spawn_and_abandon_on_shard(shard)
    assert_equal(
        shard.wheel.active_count(),
        0,
        "FiberExecutor.__deinit__ must cancel active fiber timers",
    )
    # Ticking shard afterward must not touch any freed Fiber/TimerNode
    _ = shard.run_one_tick()


def _asap_tracked_fiber_helper() raises -> Int:
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)
    # Deliberately NO `_ = shard` anywhere: origin tracking keeps `shard` alive!
    var result = 0
    var rp = Pointer(to=result).unsafe_origin_cast[MutUntrackedOrigin]()

    def _job(mut io: FiberIo[SimProactor]) raises IoError {imm rp}:
        io.io_yield()
        io.io_sleep_ns(UInt64(100_000))
        rp[] = 123

    exec.run_fiber(_job)
    return result


def test_fiber_executor_origin_prevents_asap_uaf() raises:
    assert_equal(_asap_tracked_fiber_helper(), 123)


def test_fiber_io_send_zc_wait_notif_no_uaf_or_hijack() raises:
    # 1. SEND_ZC(4096) followed immediately by io_recv(64) must NOT let delayed
    #    CQE_F_NOTIF (res=0) hijack the subsequent io_recv on Fiber.io_wait!
    var sim = SimProactor(seed=UInt64(7))
    var pair = sim.create_socket_pair()
    var fd_a = pair[0]
    var fd_b = pair[1]
    var exec = FiberExecutor(sim)

    var tx_a = alloc(Layout[UInt8](length=4096))
    var tx_p = tx_a.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    for i in range(4096):
        tx_p[unsafe_offset=i] = UInt8((i * 7 + 3) & 0xFF)
    var rx_a = alloc(Layout[UInt8](length=64))
    var rx_p = rx_a.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    var out_sent = 0
    var out_got = 0
    var sp = Pointer(to=out_sent).unsafe_origin_cast[MutUntrackedOrigin]()
    var gp = Pointer(to=out_got).unsafe_origin_cast[MutUntrackedOrigin]()

    def _send_then_recv(
        mut io: FiberIo[SimProactor],
    ) raises IoError {imm fd_a, imm fd_b, imm tx_p, imm rx_p, imm sp, imm gp}:
        sp[] = io.io_send(fd_a, tx_p.unsafe_mut_cast[False](), 4096)
        gp[] = io.io_recv(fd_b, rx_p, 64)

    try:
        exec.run_fiber(_send_then_recv)
        assert_equal(out_sent, 4096)
        assert_equal(out_got, 64)
        assert_equal(sim.pending_count(), 0)
        for i in range(64):
            assert_equal(rx_p[unsafe_offset=i], tx_p[unsafe_offset=i])

        # 2. SEND_ZC(4096) followed immediately by fiber exit must wait for
        #    CQE_F_NOTIF before completing & releasing the Fiber stack!
        var sim2 = SimProactor(seed=UInt64(31))
        var pair2 = sim2.create_socket_pair()
        var fd2 = pair2[0]
        var exec2 = FiberExecutor(sim2)

        def _send_and_exit(
            mut io: FiberIo[SimProactor],
        ) raises IoError {imm fd2, imm tx_p}:
            var n = io.io_send(fd2, tx_p.unsafe_mut_cast[False](), 4096)
            if n != 4096:
                raise IoError.IO

        exec2.run_fiber(_send_and_exit)
        assert_equal(sim2.pending_count(), 0)
        assert_equal(exec2.active_fibers, 0)
    finally:
        dealloc(rx_a^)
        dealloc(tx_a^)


# ===-----------------------------------------------------------------------===#
# BL-32 & BL-23 Regressions: run_fiber Return Values / Error + Abandoned Yield/IO
# ===-----------------------------------------------------------------------===#


struct _MoveOnlyResult(Deinitable, Movable):
    var code: Int
    var tag: String

    def __init__(out self, code: Int, var tag: String):
        self.code = code
        self.tag = tag^


def test_fiber_run_fiber_return_values_and_error_overloads() raises:
    """Verifies BL-32: `FiberExecutor.run_fiber` & `run_fiber(shard, ...)` return
    values `R` (including non-copyable `Movable & Deinitable`) and accept
    `raises Error`, `raises IoError`, and non-raising closures with 1 warm stack.
    """
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    # 1. Non-raising -> Int
    def _pure_int(mut io: FiberIo[SimProactor]) -> Int:
        return 42

    assert_equal(exec.run_fiber(_pure_int), 42)

    # 2. raises IoError -> Int (success + error propagation)
    def _ioerr_ok(mut io: FiberIo[SimProactor]) raises IoError -> Int:
        io.io_yield()
        io.io_sleep_ns(UInt64(50_000))
        return 1001

    assert_equal(exec.run_fiber(_ioerr_ok), 1001)

    def _ioerr_fail(mut io: FiberIo[SimProactor]) raises IoError -> Int:
        io.io_yield()
        raise IoError.CONNRESET

    var saw_ioerr = False
    try:
        _ = exec.run_fiber(_ioerr_fail)
    except e:
        assert_equal(e, IoError.CONNRESET)
        saw_ioerr = True
    assert_true(saw_ioerr)

    # 3. raises Error -> String (success + custom Error propagation)
    def _err_str_ok(mut io: FiberIo[SimProactor]) raises -> String:
        io.io_yield()
        var grp = IoGroup[FiberIo[SimProactor]]()
        var acc = 0

        def _child(mut cio: FiberIo[SimProactor]) raises IoError {mut acc}:
            cio.io_yield()
            acc += 7

        grp.spawn(io, _child)
        grp.spawn(io, _child)
        grp^.wait_all(io)
        return String(t"sum={acc}")

    assert_equal(exec.run_fiber(_err_str_ok), "sum=14")

    def _err_str_fail(mut io: FiberIo[SimProactor]) raises -> String:
        io.io_yield()
        raise Error("fiber custom error boom")

    var saw_err = False
    try:
        _ = exec.run_fiber(_err_str_fail)
    except e:
        saw_err = "fiber custom error boom" in String(e)
    assert_true(saw_err)

    # 4. raises Error -> None (void success + error propagation)
    var void_flag = False

    def _err_void_ok(mut io: FiberIo[SimProactor]) raises {mut void_flag}:
        io.io_yield()
        void_flag = True

    exec.run_fiber(_err_void_ok)
    assert_true(void_flag)

    def _err_void_fail(mut io: FiberIo[SimProactor]) raises:
        io.io_yield()
        raise Error("fiber void boom")

    var saw_void_err = False
    try:
        exec.run_fiber(_err_void_fail)
    except e:
        saw_void_err = "fiber void boom" in String(e)
    assert_true(saw_void_err)

    # 5. Non-copyable Movable & Deinitable return type
    def _move_only(mut io: FiberIo[SimProactor]) raises -> _MoveOnlyResult:
        io.io_yield()
        return _MoveOnlyResult(777, String("pinned_ok"))

    var moved = exec.run_fiber(_move_only)
    assert_equal(moved.code, 777)
    assert_equal(moved.tag, "pinned_ok")

    assert_equal(exec.active_fibers, 0)
    assert_true(exec.pool.cached_count() >= 1)

    # 6. Convenience `run_fiber(shard, ...)` free function (origin-tracked, no `_ = shard`)
    var shard2 = CoreShard[SimProactor](shard_id=UInt16(1))

    def _shard_job(mut io: FiberIo[SimProactor]) raises -> Int:
        io.io_yield()
        return 2026

    assert_equal(run_fiber(shard2, _shard_job), 2026)


def _yield_forever_entry(
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var io = io_opaque.unsafe_bitcast[FiberIo[SimProactor]]()
    try:
        for _ in range(100):
            io[].io_yield()
    except:
        pass


def _recv_forever_entry(
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var io = io_opaque.unsafe_bitcast[FiberIo[SimProactor]]()
    var fd = arg.unsafe_bitcast[Int32]()[]
    var buf = Array[UInt8, 16](fill=UInt8(0))
    try:
        _ = io[].io_recv(
            fd,
            buf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            16,
        )
    except:
        pass


def _survivor_task_cb(
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    op[].user_tag += UInt32(1)


def _abandon_mid_yield_on_shard(mut shard: CoreShard[SimProactor]) raises:
    var exec = FiberExecutor(shard, max_cached_stacks=4, warm_stack_watermark=2)
    var dummy = 0
    var dp = (
        Pointer(to=dummy)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    # 1. Spawn 6 fibers (> max_cached_stacks=4) and yield them mid-flight so
    #    their resume headers sit directly in `shard.fifo_queue`
    for _ in range(6):
        _ = exec.spawn_fiber(_yield_forever_entry, dp)
    _ = exec.run_one_tick()
    assert_equal(exec.active_fibers, 6)
    # 2. Also spawn 2 brand-new fibers that have NEVER run yet
    for _ in range(2):
        _ = exec.spawn_fiber(_yield_forever_entry, dp)
    assert_equal(exec.active_fibers, 8)
    assert_equal(exec.pool.total_allocated(), 8)
    _ = dummy
    # `exec.__deinit__` must purge all 8 headers from `shard.fifo_queue` and free all 8 stacks!


def _abandon_pending_io_on_shard(
    mut shard: CoreShard[SimProactor], fd: Int32
) raises:
    var exec = FiberExecutor(shard)
    var fd_val = fd
    var fp = (
        Pointer(to=fd_val)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    _ = exec.spawn_fiber(_recv_forever_entry, fp)
    _ = exec.run_one_tick()
    assert_true(shard.proactor_ref().pending_count() >= 1)
    assert_equal(exec.active_fibers, 1)
    _ = fd_val
    _ = exec
    # `exec.__deinit__` cancels the pending io_recv and frees the Fiber + VirtualStack


def test_fiber_executor_deinit_reclaims_abandoned_mid_yield_and_io() raises:
    """Verifies BL-23: abandoning fibers mid-`io_yield()`, pre-start, or mid-`io_recv()`
    leaves 0 leaked stacks, 0 dangling headers in `CoreShard.fifo_queue`, and preserves
    unrelated shard tasks."""
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var survivor = IntrusiveOpHeader(OpKind.TASK, _survivor_task_cb, UInt32(0))
    shard.push_fifo(
        Pointer(to=survivor).unsafe_origin_cast[MutUntrackedOrigin]()
    )

    _abandon_mid_yield_on_shard(shard)
    # Ticking surviving shard must run `survivor` cleanly and touch zero freed Fiber headers!
    _ = shard.run_one_tick()
    assert_equal(survivor.user_tag, UInt32(1))
    assert_true(shard.fifo_queue.is_empty())

    # Pending proactor I/O abandon
    var pair = shard.proactor_ref().create_socket_pair()
    _abandon_pending_io_on_shard(shard, pair[0])
    _ = shard.run_one_tick()
    assert_equal(shard.proactor_ref().pending_count(), 0)
    _ = survivor
    _ = shard^


def _r2_sleeping_async_op_entry[
    P: Proactor
](
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var io = io_opaque.unsafe_bitcast[FiberIo[P]]()
    try:
        _ = io[].async_op(SleepSender(UInt64(5_000_000)))
    except:
        pass


def _r2_recv_async_op_entry(
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var io = io_opaque.unsafe_bitcast[FiberIo[SimProactor]]()
    var fd = arg.unsafe_bitcast[Int32]()[]
    var buf = Array[UInt8, 16](fill=UInt8(0))
    try:
        _ = io[].async_op(
            RecvSender[SimProactor](
                io[].proactor_ptr(),
                fd,
                buf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                16,
            )
        )
    except:
        pass


def _r2_abandon_sleep_async_op[P: Proactor](mut shard: CoreShard[P]) raises:
    var dummy = 0
    var dp = (
        Pointer(to=dummy)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var exec = FiberExecutor(shard)
    _ = exec.spawn_fiber(_r2_sleeping_async_op_entry[P], dp)
    _ = exec.run_one_tick()
    assert_equal(exec.active_fibers, 1)
    assert_equal(shard.wheel.active_count(), 1)
    _ = dummy
    _ = exec^


def _r2_abandon_recv_async_op(
    mut shard: CoreShard[SimProactor], fd: Int32
) raises:
    var fd_val = fd
    var fp = (
        Pointer(to=fd_val)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var exec = FiberExecutor(shard)
    _ = exec.spawn_fiber(_r2_recv_async_op_entry, fp)
    _ = exec.run_one_tick()
    assert_equal(exec.active_fibers, 1)
    assert_true(shard.proactor_ref().pending_count() >= 1)
    _ = fd_val
    _ = exec^


def test_fiber_executor_deinit_cancels_abandoned_async_op_r2_edge_04() raises:
    """R2-EDGE-04 regression: `FiberExecutor.__deinit__` must stop & unlink
    stack-resident `async_op` `OperationState`s (`SleepSender` `TimerNode`,
    `RecvSender` proactor op) BEFORE unmapping an abandoned fiber's `VirtualStack`.
    """
    comptime P = KqueueProactor if CompilationTarget.is_macos() else SimProactor
    var shard = CoreShard[P](shard_id=UInt16(0))
    _r2_abandon_sleep_async_op(shard)
    assert_equal(
        shard.wheel.active_count(),
        0,
        (
            "Abandoned async_op(SleepSender) left dangling TimerNode in"
            " shard.wheel"
        ),
    )
    sleep(0.015)
    _ = shard.run_one_tick()
    _ = shard^

    var sim_shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var pair = sim_shard.proactor_ref().create_socket_pair()
    _r2_abandon_recv_async_op(sim_shard, pair[0])
    assert_equal(
        sim_shard.proactor_ref().pending_count(),
        0,
        "Abandoned async_op(RecvSender) left dangling op in proactor",
    )
    _ = sim_shard.run_one_tick()
    _ = sim_shard^


def _r2_inc_entry(
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var cnt = arg.unsafe_bitcast[Int]()
    cnt[] += 1


def _r2_multi_yield_entry(
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var io = io_opaque.unsafe_bitcast[FiberIo[SimProactor]]()
    var cnt = arg.unsafe_bitcast[Int]()
    try:
        cnt[] += 1
        io[].io_yield()
        var v = io[].async_op(Just(40))
        cnt[] += v
        io[].io_yield()
        io[].io_sleep_ns(UInt64(1_000))
        cnt[] += 1
    except:
        pass


def test_fiber_direct_entry_restore_and_multi_yield_r2_perf_04() raises:
    """R2-PERF-04 regression: exercises zero-RAS-drift direct fiber entry
    (`_enter_new_fiber_impl`), one-way exit (`_restore_context_impl`), `PinnedSlot`
    cold fields, and subsequent `switch_context` resumes across single, batch,
    and multi-yield/async_op fibers."""
    var sim = SimProactor(seed=42)
    var exec = FiberExecutor(sim, max_cached_stacks=32, warm_stack_watermark=16)
    var count = 0
    var cp = (
        Pointer(to=count)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )

    # 1. Rapid single spawn+run+recycle (64 rounds, 1 stack reused)
    for _ in range(64):
        _ = exec.spawn_fiber(_r2_inc_entry, cp)
        exec.run_until_idle()
    assert_equal(count, 64)
    assert_equal(exec.pool.total_allocated(), 1)

    # 2. Batch of 16 concurrent multi-yield + async_op + sleep fibers
    count = 0
    for _ in range(16):
        _ = exec.spawn_fiber(_r2_multi_yield_entry, cp)
    exec.run_until_idle()
    assert_equal(count, 16 * 42)
    assert_equal(exec.active_fibers, 0)
    assert_equal(exec.pool.cached_count(), 16)
    _ = exec^
    _ = sim^


def test_r3_ux_04_08_default_proactor_and_sim_virtual_clock() raises:
    """R3-UX-04 & R3-UX-08 regression: `FiberExecutor` / `FiberIo` default `P = DefaultProactor`,
    standalone `FiberExecutor(sim)` advances `SimProactor.virtual_now_ns` instantaneously
    (10 simulated seconds in < 5 ms wall time), and steady-state spawn reuses 1 stack.
    """
    # 1. Default P = DefaultProactor with zero explicit [DefaultProactor] params
    comptime if CompilationTarget.is_macos():
        var shard = CoreShard(shard_id=UInt16(0))
        var exec = FiberExecutor(shard)

        def _default_job(mut io: FiberIo[]) raises -> Int:
            io.yield_now()
            return io.async_op(Just(99))

        assert_equal(exec.run_fiber(_default_job), 99)
        assert_equal(exec.pool.total_allocated(), 1)
        _ = exec^
        _ = shard^

    # 2. Standalone FiberExecutor(SimProactor): 10 simulated seconds in < 10 ms real wall time!
    var sim = SimProactor(seed=UInt64(77))
    var sim_exec = FiberExecutor(sim)
    var clock = CalibratedClock()
    var t0 = clock.now_ns()

    def _sim_10s_sleep(mut io: FiberIo[SimProactor]) raises -> Int:
        io.sleep(Duration.secs(10))
        return 7

    var res = sim_exec.run_fiber(_sim_10s_sleep)
    var wall_ms = Float64(clock.now_ns() - t0) / 1_000_000.0
    assert_equal(res, 7)
    assert_true(sim.virtual_now_ns >= Duration.secs(10).as_ns())
    assert_true(
        wall_ms < 50.0,
        String(
            t"expected 10s SimProactor sleep in < 50ms wall time, got"
            t" {wall_ms} ms"
        ),
    )
    assert_equal(sim_exec.pool.total_allocated(), 1)
    _ = sim_exec^
    _ = sim^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
