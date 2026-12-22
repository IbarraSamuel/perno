"""Wave 5 Test Suite (`M5-T`): Fiber Context Switch Register Preservation, Guard-Page Bounds, & FiberIo."""

from std.atomic import Atomic, Ordering
from std.collections import Array
from std.ffi import c_int, c_size_t, c_ssize_t, c_uint, external_call
from std.memory import (
    Allocation,
    Layout,
    MaybeUninit,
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
from std.sys.compile import sanitize_address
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
from perno.core.stop import StopAwareSender, StopSource, StopToken
from perno.core.traits import OperationState, Receiver, SendInt, Sender
from perno.core.waker import TickPendingFn, TickPollHook, WaitNode
from perno.fiber.context import (
    PERNO_FIBER_DISABLE_NAKED_SWITCH,
    PERNO_FIBER_FRAME_POINTER,
    PERNO_FIBER_LINK_CALLER_FP,
    PERNO_FIBER_PAC,
    PERNO_FIBER_SAVE_FP_CTRL,
    PERNO_SANITIZE_THREAD,
    PERNO_SANITIZE_UNDEFINED,
    USE_DIRECT_FIBER_ENTRY,
    FiberContext,
    FiberContextArm64,
    FiberContextX86_64,
    asan_fiber_hooks_enabled,
    enter_new_fiber,
    init_context,
    link_caller_fp_enabled,
    naked_switch_enabled,
    restore_context,
    set_context_stack_bounds,
    switch_context,
    use_asm_oracle,
    verify_fiber_context_abi,
)
from perno.fiber.executor import (
    FIBER_DONE,
    FIBER_READY,
    FIBER_RUNNING,
    FIBER_SUSPENDED,
    Fiber,
    FiberExecutor,
    FiberIo,
    FiberSnapshot,
    fiber_state_name,
    fiber_suspend,
    op_kind_name,
    run_fiber,
    spawn_fiber,
)
from perno.fiber.stack_pool import (
    FIBER_STACK_LARGE_BYTES,
    FIBER_STACK_MEDIUM_BYTES,
    FIBER_STACK_USABLE_BYTES,
    StackPool,
    VirtualStack,
    guard_registry_active_count,
    guard_registry_chunk_count,
)
from perno.io.tcp import RecvSender
from perno.io.traits import IoGroup
from perno.mem.clock import CalibratedClock
from perno.proactor import DefaultProactor
from perno.proactor.linux_epoll import EpollProactor
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.sim import SimProactor
from perno.proactor.traits import Proactor, ProactorConfig
from perno.sched.heartbeat import ComputeCtx
from perno.sched.runtime import Runtime, RuntimeConfig
from perno.sched.worker import CoreShard
from perno.sync.channels import OneshotSender
from perno.sys.arch import os_page_size
from perno.sys.posix import (
    SS_DISABLE,
    sigaltstack,
    stack_linux_t,
    stack_macos_t,
    stack_t,
)
from perno.sys.thread import Thread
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
    comptime asan_extra = 32 if sanitize_address else 0
    comptime link_fp_extra = 8 if PERNO_FIBER_LINK_CALLER_FP else 0
    comptime expected_x86 = (
        72 if PERNO_FIBER_SAVE_FP_CTRL else 64
    ) + asan_extra + link_fp_extra
    comptime expected_arm = 176 + asan_extra + link_fp_extra
    assert_equal(size_of[FiberContextX86_64](), expected_x86)
    assert_equal(align_of[FiberContextX86_64](), 8)
    # AArch64 saves 21 8-byte callee-saved registers (x19..x28, fp, lr, sp, d8..d15)
    # plus 8-byte alignment pad so d8..d15 align on 16B boundaries = 176 B (+32 B ASan meta).
    assert_equal(size_of[FiberContextArm64](), expected_arm)
    assert_equal(align_of[FiberContextArm64](), 8)
    comptime if CompilationTarget.is_x86():
        assert_equal(size_of[FiberContext](), expected_x86)
    else:
        assert_equal(size_of[FiberContext](), expected_arm)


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
    var signaled = termsig != 0
    assert_true(
        signaled,
        "child must terminate via re-raised OS fault signal (SIG_DFL + kill)",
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
    assert_true(
        Bool(stderr_str.find("pc="))
        and Bool(stderr_str.find("sp="))
        and Bool(stderr_str.find("fp=")),
        String(
            t"missing ucontext_t pc/sp/fp registers in stderr: {stderr_str}"
        ),
    )
    assert_true(
        Bool(stderr_str.find("PERNO BACKTRACE:")),
        String(t"missing bounded backtrace in stderr: {stderr_str}"),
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


def test_fiber_io_suspend_resume_default_proactor() raises:
    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var exec = FiberExecutor[DefaultProactor](shard)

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
    var listen_fd = Int32(lfd)

    def _default_fiber_app(
        mut io: FiberIo[DefaultProactor],
    ) raises IoError {imm listen_fd, imm rsum_ptr, imm port}:
        var grp = IoGroup[FiberIo[DefaultProactor]]()

        def _server(
            mut sio: FiberIo[DefaultProactor],
        ) raises IoError {imm listen_fd, imm rsum_ptr}:
            var acc_fd = sio.io_accept(listen_fd)
            var acc_c = rebind[c_int](acc_fd)
            _ = set_nonblocking(acc_c)
            _ = set_nosigpipe(acc_c, True)
            _ = set_tcp_nodelay(acc_c, True)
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

        def _client(
            mut cio: FiberIo[DefaultProactor],
        ) raises IoError {imm port}:
            # Yield & sleep briefly so server fiber suspends on accept/recv first
            cio.io_yield()
            var cfd_c = sys_socket(AF_INET, SOCK_STREAM, 0)
            var cfd = Int32(cfd_c)
            _ = set_nonblocking(cfd_c)
            _ = set_nosigpipe(cfd_c, True)
            _ = set_tcp_nodelay(cfd_c, True)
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
        exec.run_fiber(_default_fiber_app)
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


# ===-----------------------------------------------------------------------===#
# Wave 1 Regression Tests: 1.6 Dekker Park, 9.3 Deinit/Stop, 1.5/9.4/9.8/12.8
# ===-----------------------------------------------------------------------===#


struct _DekkerOneshotThreadArgs(Movable):
    var tx: Optional[OneshotSender[SendInt]]
    var delay_secs: Float64
    var val: Int

    def __init__(
        out self,
        var tx: OneshotSender[SendInt],
        delay_secs: Float64,
        val: Int,
    ):
        self.tx = Optional(tx^)
        self.delay_secs = delay_secs
        self.val = val


def _dekker_oneshot_sender_thread(
    raw: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = raw.unsafe_bitcast[_DekkerOneshotThreadArgs]()
    if a[].delay_secs > 0.0:
        sleep(a[].delay_secs)
    var tx = a[].tx.take()
    _ = tx^.send(SendInt(a[].val))
    return raw


def test_w1_1_6_fiber_dekker_park_cross_thread_oneshot_wake() raises:
    """Gap 1.6 regression: a parked `FiberExecutor(shard)` MUST transition
    `CoreShard._park_state` to `PARK_PARKED` + SeqCst fence so cross-thread
    `OneshotSender.send` reliably wakes `poll_and_wait` with zero lost wakeups.
    """
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return
    comptime P = KqueueProactor if CompilationTarget.is_macos() else EpollProactor
    var shard = CoreShard[P](shard_id=UInt16(0))
    var exec = FiberExecutor[P](shard)

    # 1. Delayed cross-thread wake while fiber executor is deeply parked in OS poll_and_wait
    var tx1, rx1 = shard.oneshot[SendInt]()
    var rx1_opt = Optional(rx1^)
    var rx1_ptr = Pointer(to=rx1_opt).unsafe_origin_cast[MutUntrackedOrigin]()
    var targs1 = _DekkerOneshotThreadArgs(tx1^, 0.015, 98765)
    var th1 = Thread.spawn(
        _dekker_oneshot_sender_thread,
        Pointer(to=targs1)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )

    def _await_rx1(mut io: FiberIo[P]) raises IoError {imm rx1_ptr} -> Int:
        var r = rx1_ptr[].take()
        var v = io.async_op(r^)
        return v.value

    var got1 = exec.run_fiber(_await_rx1)
    _ = th1.join()
    assert_equal(got1, 98765)
    _ = targs1
    _ = rx1_opt

    # 2. Rapid 32-round zero-delay Dekker race stress (hitting park/wake race window)
    for r in range(32):
        var tx, rx = shard.oneshot[SendInt]()
        var rx_opt = Optional(rx^)
        var rx_ptr = Pointer(to=rx_opt).unsafe_origin_cast[MutUntrackedOrigin]()
        var targs = _DekkerOneshotThreadArgs(tx^, 0.0, 1000 + r)
        var th = Thread.spawn(
            _dekker_oneshot_sender_thread,
            Pointer(to=targs)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )

        def _await_rx(mut io: FiberIo[P]) raises IoError {imm rx_ptr} -> Int:
            var rx_val = rx_ptr[].take()
            var v = io.async_op(rx_val^)
            return v.value

        var got = exec.run_fiber(_await_rx)
        _ = th.join()
        assert_equal(got, 1000 + r)
        _ = targs
        _ = rx_opt

    assert_equal(exec.active_fibers, 0)
    _ = exec^
    _ = shard^


def test_w1_1_6_fiber_dekker_park_blocking_file_pool_wake() raises:
    """Gap 1.6 regression: `BlockingFilePool` completions inside a shard-backed
    `FiberExecutor` MUST wake parked `poll_and_wait` via `CoreShard.doorbell()`.
    """
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return
    comptime P = KqueueProactor if CompilationTarget.is_macos() else EpollProactor
    var shard = CoreShard[P](shard_id=UInt16(0))
    _ = shard.doorbell()
    var exec = FiberExecutor[P](shard)

    var tmp_path = String("/tmp/perno_w1_dekker_file_test.bin")
    var open_flags: c_int = c_int(
        0x0202
    ) if CompilationTarget.is_macos() else c_int(0x0042)
    # O_RDWR | O_CREAT | O_TRUNC: macOS = 0x0602, Linux = 0x0242
    var flags: c_int = c_int(0x0602) if CompilationTarget.is_macos() else c_int(
        0x0242
    )
    _ = open_flags
    var path_ptr = Pointer(to=tmp_path).unsafe_origin_cast[MutUntrackedOrigin]()

    def _file_job(
        mut io: FiberIo[P],
    ) raises IoError {imm path_ptr, imm flags} -> Int:
        var fd = io.io_file_open(path_ptr[], flags, c_int(0o644))
        var tx = Array[UInt8, 16](fill=UInt8(0))
        for i in range(16):
            tx[i] = UInt8(0x40 + i)
        var n_w = io.io_file_write(fd, tx.unsafe_ptr().as_imm(), 16, Int64(0))
        io.io_fsync(fd, False)
        var rx = Array[UInt8, 16](fill=UInt8(0))
        var n_r = io.io_file_read(
            fd,
            rx.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            16,
            Int64(0),
        )
        io.io_close(fd)
        if n_w != 16 or n_r != 16:
            raise IoError.IO
        var sum = 0
        for i in range(16):
            if rx[i] != UInt8(0x40 + i):
                raise IoError.IO
            sum += Int(rx[i])
        return sum

    var res = exec.run_fiber(_file_job)
    _ = external_call["unlink", c_int](tmp_path.as_c_string_span())
    assert_equal(res, 16 * 0x40 + 120)
    assert_equal(exec.active_fibers, 0)
    _ = exec^
    _ = shard^


struct _StoppableAcceptAbandonArg(Movable):
    var listen_fd: Int32
    var stop_src: MutPointer[StopSource, MutUntrackedOrigin]
    var got_err_code: Int32

    def __init__(
        out self,
        listen_fd: Int32,
        stop_src: MutPointer[StopSource, MutUntrackedOrigin],
    ):
        self.listen_fd = listen_fd
        self.stop_src = stop_src
        self.got_err_code = 0


def _stoppable_accept_entry(
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    raw_arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var io = io_opaque.unsafe_bitcast[FiberIo[SimProactor]]()
    var a = raw_arg.unsafe_bitcast[_StoppableAcceptAbandonArg]()
    try:
        _ = io[].io_accept_stoppable(a[].listen_fd, a[].stop_src[].token())
    except e:
        a[].got_err_code = e.code


def test_w1_9_3_deinit_drain_and_stoppable_accept_no_shadowing() raises:
    """Gap 9.3 regression:
    1. `io_accept_stoppable` forwards caller `StopToken` cancellation.
    2. `io_accept_stoppable` does NOT shadow executor `active_stop_src`:
       abandoning the fiber cancels the accept op AND unlinks the external
       forwarding callback so later `caller_stop.request_stop()` cannot UAF.
    3. Abandoning a fiber mid-`SEND_ZC` (`WAIT_NOTIF`) drains `CQE_F_NOTIF`
       in `FiberExecutor.__deinit__` before unmapping the fiber stack.
    """
    # 1. Caller StopToken cancels io_accept_stoppable cleanly
    var sim = SimProactor(seed=UInt64(11))
    var lfd = sim.virtual_tcp_bind(UInt16(0))
    var caller_stop = StopSource()
    var arg1 = _StoppableAcceptAbandonArg(
        lfd, Pointer(to=caller_stop).unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var exec1 = FiberExecutor(sim)
    _ = exec1.spawn_fiber(
        _stoppable_accept_entry,
        Pointer(to=arg1)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    _ = exec1.run_one_tick()
    assert_equal(exec1.active_fibers, 1)
    assert_true(sim.pending_count() >= 1)
    _ = caller_stop.request_stop(exec1._wh)
    exec1.run_until_idle()
    assert_equal(exec1.active_fibers, 0)
    assert_equal(sim.pending_count(), 0)
    assert_true(arg1.got_err_code < 0)
    _ = exec1^

    # 2. Abandon fiber in io_accept_stoppable WITHOUT triggering caller_stop:
    #    __deinit__ must cancel accept via active_stop_src AND unlink caller_stop cb!
    var sim2 = SimProactor(seed=UInt64(22))
    var lfd2 = sim2.virtual_tcp_bind(UInt16(0))
    var caller_stop2 = StopSource()
    var arg2 = _StoppableAcceptAbandonArg(
        lfd2, Pointer(to=caller_stop2).unsafe_origin_cast[MutUntrackedOrigin]()
    )

    def _run_abandon_accept(
        mut s: SimProactor,
        mut a: _StoppableAcceptAbandonArg,
    ) raises:
        var ex = FiberExecutor(s)
        _ = ex.spawn_fiber(
            _stoppable_accept_entry,
            Pointer(to=a)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        _ = ex.run_one_tick()
        assert_equal(ex.active_fibers, 1)
        assert_true(s.pending_count() >= 1)
        _ = ex^
        # `ex.__deinit__` runs here: must cancel & drain accept AND unlink forwarding cb!

    _run_abandon_accept(sim2, arg2)
    assert_equal(
        sim2.pending_count(),
        0,
        (
            "io_accept_stoppable must NOT shadow executor active_stop_src on"
            " abandon"
        ),
    )
    # Triggering caller_stop2 AFTER stack unmap must NOT touch freed fiber stack!
    var dummy_wh = WorkerHandle.standalone(
        MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=8), UInt16(0)
    )
    assert_true(caller_stop2.request_stop(dummy_wh))
    _ = arg2
    _ = sim2^
    _ = sim^

    # 3. Abandon fiber mid-SEND_ZC (WAIT_NOTIF) -> __deinit__ MUST flush + drain
    #    CQE_F_NOTIF before unmapping the fiber stack!
    var sim3 = SimProactor(seed=UInt64(33))
    var pair3 = sim3.create_socket_pair()
    var fd3 = pair3[0]
    var buf3_alloc = alloc(Layout[UInt8](length=4096))
    var buf3_ptr = buf3_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    for i in range(4096):
        buf3_ptr[unsafe_offset=i] = UInt8(i & 0xFF)

    def _run_abandon_send_zc(
        mut s: SimProactor,
        fd: Int32,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
    ) raises:
        var ex = FiberExecutor(s)

        def _send_zc_entry(
            io_opaque: MutOpaquePointer[MutUntrackedOrigin],
            raw_arg: MutOpaquePointer[MutUntrackedOrigin],
        ):
            var io = io_opaque.unsafe_bitcast[FiberIo[SimProactor]]()
            var pair_arg = raw_arg.unsafe_bitcast[
                Tuple[Int32, MutPointer[UInt8, MutUntrackedOrigin]]
            ]()
            try:
                _ = io[].io_send(
                    pair_arg[][0],
                    pair_arg[][1].unsafe_mut_cast[False](),
                    4096,
                )
            except:
                pass

        var pa = (fd, buf)
        _ = ex.spawn_fiber(
            _send_zc_entry,
            Pointer(to=pa)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        _ = ex.run_one_tick()
        assert_equal(ex.active_fibers, 1)
        assert_true(s.pending_count() >= 1)
        _ = pa
        _ = ex^
        # `ex.__deinit__` runs here and MUST drain pending SEND_ZC / CQE_F_NOTIF!

    try:
        _run_abandon_send_zc(sim3, fd3, buf3_ptr)
        assert_equal(
            sim3.pending_count(),
            0,
            (
                "FiberExecutor.__deinit__ must drain SEND_ZC/WAIT_NOTIF before"
                " unmap"
            ),
        )
    finally:
        dealloc(buf3_alloc^)
    _ = sim3^


def test_w1_1_5_stack_pool_multi_size_class_reuse() raises:
    """Gap 1.5 regression: `StackPool` pools 64 KiB, 256 KiB, and 1 MiB classes
    with zero-`mmap` warm reuse across all three size classes."""
    var pool = StackPool(max_cached=8, warm_watermark=4)

    # 1. Acquire one stack from each class (including intermediate rounding)
    var s64 = pool.acquire(FIBER_STACK_USABLE_BYTES)
    var s256 = pool.acquire(131_072)  # rounds up -> 256 KiB class
    var s1m = pool.acquire(524_288)  # rounds up -> 1 MiB class
    assert_equal(s64[].usable_bytes(), FIBER_STACK_USABLE_BYTES)
    assert_equal(s256[].usable_bytes(), FIBER_STACK_MEDIUM_BYTES)
    assert_equal(s1m[].usable_bytes(), FIBER_STACK_LARGE_BYTES)
    assert_equal(pool.total_allocated(), 3)

    pool.release(s64)
    pool.release(s256)
    pool.release(s1m)
    assert_equal(pool.cached_count(), 3)
    comptime if FIBER_STACK_USABLE_BYTES == FIBER_STACK_MEDIUM_BYTES:
        # Under ASan/TSan, default fiber stack class is raised to 256 KiB,
        # coalescing default and medium stacks into the 256 KiB bucket.
        assert_equal(pool.cached_count_for_size(FIBER_STACK_USABLE_BYTES), 2)
        assert_equal(pool.cached_count_for_size(FIBER_STACK_MEDIUM_BYTES), 2)
    else:
        assert_equal(pool.cached_count_for_size(FIBER_STACK_USABLE_BYTES), 1)
        assert_equal(pool.cached_count_for_size(FIBER_STACK_MEDIUM_BYTES), 1)
    assert_equal(pool.cached_count_for_size(FIBER_STACK_LARGE_BYTES), 1)

    # 2. 16 warm acquire/release rounds per class -> ZERO additional mmap allocations!
    for _ in range(16):
        var a64 = pool.acquire(FIBER_STACK_USABLE_BYTES)
        var a256 = pool.acquire(FIBER_STACK_MEDIUM_BYTES)
        var a1m = pool.acquire(FIBER_STACK_LARGE_BYTES)
        assert_equal(a64[].usable_bytes(), FIBER_STACK_USABLE_BYTES)
        assert_equal(a256[].usable_bytes(), FIBER_STACK_MEDIUM_BYTES)
        assert_equal(a1m[].usable_bytes(), FIBER_STACK_LARGE_BYTES)
        pool.release(a64)
        pool.release(a256)
        pool.release(a1m)

    assert_equal(
        pool.total_allocated(),
        3,
        (
            "all 3 size classes (64K/256K/1M) must reuse cached stacks without"
            " mmap"
        ),
    )
    assert_equal(pool.total_reclaimed(), 0)

    # 3. Oversized (> 1 MiB) stack works unpooled and frees on release
    var s2m = pool.acquire(2 * FIBER_STACK_LARGE_BYTES)
    assert_equal(s2m[].usable_bytes(), 2 * FIBER_STACK_LARGE_BYTES)
    assert_equal(pool.total_allocated(), 4)
    pool.release(s2m)
    assert_equal(pool.cached_count(), 3)


def test_w1_1_5_9_4_guard_registry_over_1024_and_nested_altstack() raises:
    """Gap 1.5 + 9.4 regression:
    1. Lock-free chunked `_GuardRegistry` scales past 1,024 simultaneous stacks
       with every stack registered and O(1) unregistered cleanly.
    2. Nested `StackPool.ensure_sigaltstack_installed()` saves & restores the
       enclosing altstack instead of clobbering it with `SS_DISABLE`.
    """
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return

    # 1. Scale past 1,024 simultaneous live VirtualStacks (1,100 > 1,024)
    comptime N_STACKS = 1100
    var base_active = guard_registry_active_count()
    var stacks_mem = alloc(
        Layout[MutPointer[VirtualStack, MutUntrackedOrigin]](length=N_STACKS)
    )
    var stacks_ptr = stacks_mem.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var created = 0
    try:
        for i in range(N_STACKS):
            var st_a = alloc(Layout[VirtualStack](length=1))
            var st_p = st_a.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ]()

            def _mk_vs() -> VirtualStack:
                return VirtualStack()

            st_p.unsafe_write(init_with=_mk_vs)
            try:
                st_p[].init_mapped(FIBER_STACK_USABLE_BYTES)
            except e:
                st_p.unsafe_deinit_pointee()
                dealloc(st_a^)
                raise e^
            _ = st_a^.unsafe_leak()
            stacks_ptr.unsafe_offset(i)[] = st_p
            created += 1
            assert_true(
                st_p[].is_guard_registered(),
                (
                    "every stack beyond 1,024 must register in growable"
                    " _GuardRegistry"
                ),
            )
        assert_true(guard_registry_active_count() >= base_active + N_STACKS)
        assert_true(guard_registry_chunk_count() >= 5)
    finally:
        for i in range(created):
            var st_p = stacks_ptr.unsafe_offset(i)[]
            st_p.unsafe_deinit_pointee()
            dealloc(
                Allocation(
                    unsafe_owned_ptr=st_p,
                    layout=Layout[VirtualStack](length=1),
                )
            )
        dealloc(stacks_mem^)

    assert_equal(
        guard_registry_active_count(),
        base_active,
        "all >1,024 guard slots must unregister cleanly",
    )

    # 2. Nested sigaltstack save & restore (must NOT clobber outer altstack!)
    var outer = StackPool(max_cached=2)
    outer.ensure_sigaltstack_installed()

    var before_inner = stack_t()
    assert_equal(
        sigaltstack(
            None,
            Optional(
                Pointer(to=before_inner)
                .unsafe_bitcast[stack_t]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            ),
        ),
        c_int(0),
    )

    def _run_inner_altstack() raises:
        var inner = StackPool(max_cached=2)
        inner.ensure_sigaltstack_installed()
        _ = inner^

    _run_inner_altstack()

    var after_inner = stack_t()
    assert_equal(
        sigaltstack(
            None,
            Optional(
                Pointer(to=after_inner)
                .unsafe_bitcast[stack_t]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            ),
        ),
        c_int(0),
    )

    comptime if CompilationTarget.is_macos():
        var bm = Pointer(to=before_inner).unsafe_bitcast[stack_macos_t]()
        var am = Pointer(to=after_inner).unsafe_bitcast[stack_macos_t]()
        assert_equal(am[].ss_flags & SS_DISABLE, c_int(0))
        assert_equal(
            UInt(Int(am[].ss_sp.value())),
            UInt(Int(bm[].ss_sp.value())),
            "inner StackPool.__deinit__ must restore outer sigaltstack ss_sp",
        )
    else:
        var bl = Pointer(to=before_inner).unsafe_bitcast[stack_linux_t]()
        var al = Pointer(to=after_inner).unsafe_bitcast[stack_linux_t]()
        assert_equal(al[].ss_flags & SS_DISABLE, c_int(0))
        assert_equal(
            UInt(Int(al[].ss_sp.value())),
            UInt(Int(bl[].ss_sp.value())),
            "inner StackPool.__deinit__ must restore outer sigaltstack ss_sp",
        )
    _ = outer^


def _root_sentinel_noop(raw: MutOpaquePointer[MutUntrackedOrigin]):
    pass


def test_w1_9_8_12_8_root_return_sentinel_zeroed() raises:
    """Gap 9.8 + 12.8 regression: `init_context` zeroes the root frame/return
    sentinel even on dirty pooled stacks so debuggers/profilers terminate
    unwinding cleanly at fiber entry."""
    var stack = _AlignedStack(65536)
    var top = stack.top()
    # Poison the top 32 bytes of the stack with non-zero garbage
    var poison = MutPointer[UInt64, MutUntrackedOrigin](
        unsafe_from_address=Int(top - UInt(32))
    )
    for i in range(4):
        poison[unsafe_offset=i] = UInt64(0xDEADBEEF_CAFEBABE)

    var ctx = FiberContext()
    var dummy = 0
    init_context(
        ctx,
        top,
        _root_sentinel_noop,
        Pointer(to=dummy)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )

    comptime if CompilationTarget.is_x86():
        var root_slot = MutPointer[UInt64, MutUntrackedOrigin](
            unsafe_from_address=Int(top - UInt(8))
        )[]
        assert_equal(
            root_slot,
            UInt64(0),
            "x86_64 init_context must zero root return slot at top - 8",
        )
    else:
        var s0 = MutPointer[UInt64, MutUntrackedOrigin](
            unsafe_from_address=Int(top - UInt(16))
        )[unsafe_offset=0]
        var s1 = MutPointer[UInt64, MutUntrackedOrigin](
            unsafe_from_address=Int(top - UInt(16))
        )[unsafe_offset=1]
        assert_equal(
            s0,
            UInt64(0),
            "ARM64 init_context must zero root frame sentinel fp at top - 16",
        )
        assert_equal(
            s1,
            UInt64(0),
            "ARM64 init_context must zero root frame sentinel lr at top - 8",
        )
    _ = dummy
    _ = stack


# ===-----------------------------------------------------------------------===#
# Wave 2 Tests: 13.7 Admission Cap, 12.7 dump_fibers(), 12.5 ASAN Hooks
# ===-----------------------------------------------------------------------===#


def _w2_sleep_tagged_entry(
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var io = io_opaque.unsafe_bitcast[FiberIo[SimProactor]]()
    try:
        io[].io_sleep_ns(UInt64(5_000_000_000))
    except:
        pass


def test_w2_13_7_fiber_admission_cap_max_active_fibers() raises:
    """Gap 13.7: `FiberExecutor.max_active_fibers` enforces admission cap with
    `ENOMEM` BEFORE allocating extra mmap stacks (preventing `vm.max_map_count`
    exhaustion), and restores capacity once fibers complete."""
    var sim = SimProactor(seed=UInt64(137))
    var exec = FiberExecutor(sim, max_active_fibers=3)
    assert_equal(exec.max_active_fibers(), 3)

    var dummy = 0
    var dp = (
        Pointer(to=dummy)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    _ = exec.spawn_fiber(_noop_fiber_entry, dp, tag="cap-1")
    _ = exec.spawn_fiber(_noop_fiber_entry, dp, tag="cap-2")
    _ = exec.spawn_fiber(_noop_fiber_entry, dp, tag="cap-3")
    assert_equal(exec.active_fibers, 3)
    assert_equal(exec.pool.total_allocated(), 3)

    # 4th spawn must fail with ENOMEM without allocating a 4th VirtualStack
    var rejected = False
    try:
        _ = exec.spawn_fiber(_noop_fiber_entry, dp, tag="cap-4-reject")
    except e:
        rejected = "ENOMEM" in String(e)
    assert_true(rejected, "4th fiber must be rejected with ENOMEM at cap=3")
    assert_equal(exec.active_fibers, 3)
    assert_equal(
        exec.pool.total_allocated(),
        3,
        "rejected spawn must not mmap a 4th VirtualStack",
    )

    # Also verify FiberIo / IoGroup surfaces IoError.NOMEM at the cap
    var io_err_nomem = False
    var top_io = FiberIo[SimProactor](exec)
    var grp = IoGroup[FiberIo[SimProactor]]()

    def _cap_child(mut cio: FiberIo[SimProactor]) raises IoError:
        pass

    try:
        grp.spawn(top_io, _cap_child)
    except err:
        io_err_nomem = err == IoError.NOMEM
    assert_true(io_err_nomem, "IoGroup.spawn must surface IoError.NOMEM at cap")
    _ = grp^

    # Drain all 3 fibers -> slots freed -> new spawns succeed cleanly
    exec.run_until_idle()
    assert_equal(exec.active_fibers, 0)
    _ = exec.spawn_fiber(_noop_fiber_entry, dp)
    _ = exec.spawn_fiber(_noop_fiber_entry, dp)
    _ = exec.spawn_fiber(_noop_fiber_entry, dp)
    exec.run_until_idle()
    assert_equal(exec.active_fibers, 0)

    # Unbounding via set_max_active_fibers(0) lifts the cap
    exec.set_max_active_fibers(0)
    assert_equal(exec.max_active_fibers(), 0)
    for _ in range(5):
        _ = exec.spawn_fiber(_noop_fiber_entry, dp)
    assert_equal(exec.active_fibers, 5)
    exec.run_until_idle()
    assert_equal(exec.active_fibers, 0)
    _ = dummy


def test_w2_12_7_live_fiber_introspection_dump_fibers() raises:
    """Gap 12.7: cold `Fiber` metadata (`fiber_id`, `tag`, `state_entered_ns`,
    `wait_fd` in `io_wait.header.user_tag`) and `FiberExecutor.dump_fibers()` /
    `collect_fiber_snapshots()` report live blocked fibers cleanly with zero
    uninitialized reads."""
    var shard = CoreShard[SimProactor](shard_id=UInt16(3))
    var pair = shard.proactor_ref().create_socket_pair()
    var fd_rx = pair[0]
    var exec = FiberExecutor(shard)

    var fd_arg = fd_rx
    var fd_ptr = (
        Pointer(to=fd_arg)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var dummy = 0
    var dp = (
        Pointer(to=dummy)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )

    # 1. Spawn a fiber blocked on io_recv(fd_rx) and a fiber blocked on sleep
    var f_recv = exec.spawn_fiber(
        _recv_forever_entry, fd_ptr, tag="http-conn-rx"
    )
    var f_sleep = exec.spawn_fiber(
        _w2_sleep_tagged_entry, dp, tag="timer-worker"
    )
    assert_true(f_recv[].fiber_id >= UInt64(1))
    assert_equal(f_sleep[].fiber_id, f_recv[].fiber_id + UInt64(1))

    # Run one tick so both fibers enter their blocking waits and suspend
    _ = exec.run_one_tick()
    assert_equal(f_recv[].state, FIBER_SUSPENDED)
    assert_equal(f_sleep[].state, FIBER_SUSPENDED)

    # Spawn a 3rd fiber that has NOT started yet (READY / RUN_QUEUE)
    var f_queued = exec.spawn_fiber(_noop_fiber_entry, dp, tag="queued-job")
    assert_equal(f_queued[].state, FIBER_READY)

    # Advance virtual clock by 25ms without waking the 5s sleep
    shard.proactor_ref().virtual_now_ns += UInt64(25_000_000)

    var snaps = exec.collect_fiber_snapshots()
    assert_equal(len(snaps), 3)

    var saw_recv = False
    var saw_sleep = False
    var saw_queued = False
    for i in range(len(snaps)):
        var s = snaps[i].copy()
        if s.tag == "http-conn-rx":
            saw_recv = True
            assert_equal(s.state, FIBER_SUSPENDED)
            assert_equal(s.blocked_op_kind, OpKind.RECV)
            assert_equal(s.wait_fd, fd_rx)
            assert_true(s.wait_age_ms >= UInt64(25))
            assert_true(s.stack_used > 0)
            assert_equal(s.stack_usable, FIBER_STACK_USABLE_BYTES)
            assert_true(s.pc != UInt64(0))
        elif s.tag == "timer-worker":
            saw_sleep = True
            assert_equal(s.state, FIBER_SUSPENDED)
            assert_equal(s.blocked_op_kind, OpKind.TIMEOUT)
            assert_equal(s.wait_fd, Int32(-1))
            assert_true(s.wait_age_ms >= UInt64(25))
            assert_true(s.stack_used > 0)
        elif s.tag == "queued-job":
            saw_queued = True
            assert_equal(s.state, FIBER_READY)
            assert_equal(s.wait_fd, Int32(-1))
            assert_true(s.pc != UInt64(0))
    assert_true(saw_recv, "missing http-conn-rx snapshot")
    assert_true(saw_sleep, "missing timer-worker snapshot")
    assert_true(saw_queued, "missing queued-job snapshot")

    var table = exec.dump_fibers_to_string()
    assert_true("Perno Live Fibers (active=3" in table)
    assert_true("shard=3" in table)
    assert_true("http-conn-rx" in table)
    assert_true(String(t"RECV(fd={fd_rx})") in table)
    assert_true("timer-worker" in table)
    assert_true("SLEEP/TIMEOUT" in table)
    assert_true("queued-job" in table)
    assert_true("RUN_QUEUE" in table)
    assert_true("0x" in table)

    # Also verify self-dump from inside a RUNNING fiber (before ever yielding)
    var self_dump = String()
    var sd_ptr = Pointer(to=self_dump).unsafe_origin_cast[MutUntrackedOrigin]()
    var cur_id: UInt64 = 0
    var cid_ptr = Pointer(to=cur_id).unsafe_origin_cast[MutUntrackedOrigin]()

    def _self_inspect(
        mut io: FiberIo[SimProactor],
    ) raises IoError {imm sd_ptr, imm cid_ptr}:
        io.set_current_fiber_tag("admin-dump")
        cid_ptr[] = io.current_fiber_id()
        sd_ptr[] = io.dump_fibers_to_string()

    var exec2 = FiberExecutor(shard)
    exec2.run_fiber(_self_inspect)
    assert_true(cur_id >= UInt64(1))
    assert_true("admin-dump" in self_dump)
    assert_true("ON_CPU" in self_dump)
    assert_equal(fiber_state_name(FIBER_RUNNING), "RUNNING")
    assert_equal(op_kind_name(OpKind.ACCEPT), "ACCEPT")
    _ = exec2^
    _ = exec^
    _ = fd_arg
    _ = dummy
    _ = shard^


def test_w2_12_5_asan_fiber_hook_api_and_stack_bounds() raises:
    """Gap 12.5: verifies `asan_fiber_hooks_enabled()`, `set_context_stack_bounds`,
    and `init_context(..., stack_bottom, stack_size)` compile and run with zero
    overhead in normal builds while preserving exact `FiberContext` ABI sizes.
    """
    verify_fiber_context_abi()
    if (
        not asan_fiber_hooks_enabled()
        and not PERNO_FIBER_LINK_CALLER_FP
        and not PERNO_FIBER_SAVE_FP_CTRL
    ):
        assert_equal(size_of[FiberContextX86_64](), 64)
        assert_equal(size_of[FiberContextArm64](), 176)

    var stack = _AlignedStack(65536)
    var ctx = FiberContext()
    var dummy = 0
    var bot = stack.top() - UInt(65536)
    init_context(
        ctx,
        stack.top(),
        _root_sentinel_noop,
        Pointer(to=dummy)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        bot,
        UInt(65536),
    )
    set_context_stack_bounds(ctx, bot, UInt(65536))
    _ = dummy
    _ = stack


@fieldwise_init
struct _DirectEntryTestArg(TrivialRegisterPassable):
    var main_ctx: MutPointer[FiberContext, MutUntrackedOrigin]
    var fiber_ctx: MutPointer[FiberContext, MutUntrackedOrigin]
    var step: Int


def _direct_entry_test_fn(raw: MutOpaquePointer[MutUntrackedOrigin]):
    var a = raw.unsafe_bitcast[_DirectEntryTestArg]()
    a[].step = 1
    switch_context(a[].fiber_ctx, a[].main_ctx)
    a[].step = 2
    restore_context(a[].main_ctx)


def test_w1_9_8_naked_switch_guards_and_direct_entry_fallback() raises:
    """Gap 9.8: verifies `_USE_NAKED_SWITCH` disables direct/naked switching
    under sanitizer/FP/PAC/override flags and that both naked and frame-safe
    fallback paths execute `enter_new_fiber`/`switch_context`/`restore_context`
    cleanly.
    """
    var any_guard = (
        PERNO_SANITIZE_THREAD
        or PERNO_SANITIZE_UNDEFINED
        or PERNO_FIBER_FRAME_POINTER
        or PERNO_FIBER_PAC
        or PERNO_FIBER_DISABLE_NAKED_SWITCH
        or asan_fiber_hooks_enabled()
    )
    if any_guard:
        assert_false(naked_switch_enabled())
        assert_false(USE_DIRECT_FIBER_ENTRY)
    if use_asm_oracle():
        assert_false(USE_DIRECT_FIBER_ENTRY)

    if not asan_fiber_hooks_enabled():
        var stack = _AlignedStack(65536)
        var main_ctx = FiberContext()
        var fiber_ctx = FiberContext()
        var m_ptr = Pointer(to=main_ctx).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var f_ptr = Pointer(to=fiber_ctx).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var arg = _DirectEntryTestArg(m_ptr, f_ptr, 0)
        var arg_ptr = (
            Pointer(to=arg)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        enter_new_fiber(
            m_ptr, UInt64(stack.top()), _direct_entry_test_fn, arg_ptr
        )
        assert_equal(arg.step, 1)
        switch_context(m_ptr, f_ptr)
        assert_equal(arg.step, 2)
        _ = stack
        _ = arg
        _ = main_ctx
        _ = fiber_ctx


def test_w2_1_1_fiber_spawn_blocking_and_async_compute() raises:
    """Gap 1.1: verifies `FiberIo.spawn_blocking`, `spawn_blocking_stoppable`,
    and `async_compute` suspend & resume fibers cleanly across both real parked
    E-core blocking pools (Dekker wake onto home shard) and P-core work-stealing
    compute queues.
    """
    # 1. CoreShard[SimProactor] without blocking pool: fallback onto stealable send queue
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _sim_offload_job(mut io: FiberIo[SimProactor]) raises IoError -> Int:
        def _blk_pure() -> Int:
            return 100

        def _blk_raise() raises -> Int:
            return 23

        def _blk_fail() raises -> Int:
            raise Error("boom")

        def _blk_stop(tok: StopToken) raises -> Int:
            if tok.stop_requested():
                raise Error("stopped")
            return 7

        def _cmp_pure(mut ctx: ComputeCtx) -> Int:
            return 1000 + Int(ctx.worker_id)

        def _cmp_raise(mut ctx: ComputeCtx) raises -> Int:
            return 2000

        var a = io.spawn_blocking(_blk_pure)
        var b = io.spawn_blocking(_blk_raise)
        var saw_io_err = False
        try:
            _ = io.spawn_blocking(_blk_fail)
        except err:
            var detail = io.take_last_offload_error()
            saw_io_err = (
                err == IoError.IO and Bool(detail) and detail.value() == "boom"
            )
        if not saw_io_err:
            raise IoError.INVAL

        var ss = StopSource()
        var c = io.spawn_blocking_stoppable(_blk_stop, ss.token())
        _ = ss.request_stop(io.worker())
        var saw_stopped = False
        try:
            _ = io.spawn_blocking_stoppable(_blk_stop, ss.token())
        except err:
            saw_stopped = err == IoError.STOPPED
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](Pointer(to=ss).unsafe_bitcast[NoneType]())
        if not saw_stopped or not ss.stop_requested():
            raise IoError.INVAL

        var d = io.async_compute(_cmp_pure)
        var e = io.async_compute(_cmp_raise)
        return a + b + c + d + e

    var total = exec.run_fiber(_sim_offload_job)
    assert_equal(total, 100 + 23 + 7 + 1000 + 2000)

    # 2. Standalone FiberExecutor fallback for spawn_blocking
    var sim = SimProactor(seed=UInt64(11))
    var standalone_exec = FiberExecutor(sim)

    def _standalone_blk(mut io: FiberIo[SimProactor]) raises IoError -> Int:
        def _work() -> Int:
            return 42

        def _fail_standalone() raises -> Int:
            raise Error("standalone-offload-boom")

        var saw_detail = False
        try:
            _ = io.spawn_blocking(_fail_standalone)
        except err:
            var d = io.take_last_offload_error()
            saw_detail = (
                err == IoError.IO
                and Bool(d)
                and d.value() == "standalone-offload-boom"
            )
        if not saw_detail:
            raise IoError.INVAL

        return io.spawn_blocking(_work)

    assert_equal(standalone_exec.run_fiber(_standalone_blk), 42)
    _ = standalone_exec^
    _ = sim^

    # 3. Live Runtime with 2 P-shards + 1 parked E-core blocking worker:
    #    verifies fiber suspends -> Dekker parks -> E-core worker executes
    #    spawn_blocking on a DIFFERENT OS thread -> wakes fiber back onto its
    #    exact home P-shard OS thread, AND async_compute runs cleanly!
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        comptime LiveP = (
            KqueueProactor if CompilationTarget.is_macos() else EpollProactor
        )
        var cfg = RuntimeConfig(
            num_p_shards=2, num_e_workers=1, enable_ecore_offload=True
        )
        var rt = Runtime[LiveP](cfg)
        rt.start()
        var before_tid: UInt64 = 0
        var worker_tid: UInt64 = 0
        var after_tid: UInt64 = 0
        var btp = Pointer(to=before_tid).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var wtp = Pointer(to=worker_tid).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var atp = Pointer(to=after_tid).unsafe_origin_cast[MutUntrackedOrigin]()

        def _live_offload(
            mut io: FiberIo[LiveP],
        ) raises IoError {imm btp, imm wtp, imm atp}:
            btp[] = external_call["pthread_self", UInt64]()

            def _bg_work() raises {imm wtp} -> Int:
                sleep(0.005)
                wtp[] = external_call["pthread_self", UInt64]()
                return 777

            var v = io.spawn_blocking(_bg_work)
            atp[] = external_call["pthread_self", UInt64]()
            if v != 777:
                raise IoError.INVAL

            def _cmp_work(mut ctx: ComputeCtx) -> Int:
                return 1234

            var cv = io.async_compute(_cmp_work)
            if cv != 1234:
                raise IoError.INVAL

        rt.run_fiber(_live_offload)
        rt.shutdown()

        assert_true(before_tid != UInt64(0))
        assert_equal(
            after_tid,
            before_tid,
            "fiber must resume on its home reactor P-shard OS thread",
        )
        assert_true(worker_tid != UInt64(0), "E-core pool must execute job")
        assert_true(
            worker_tid != before_tid,
            "spawn_blocking must run on a different OS thread from reactor",
        )

    _ = exec^
    _ = shard^


@inline(.always)
def _read_current_fp() -> UInt:
    comptime if CompilationTarget.is_arm():
        return inlined_assembly[
            "mov $0, x29",
            UInt,
            constraints="=r",
            has_side_effect=True,
        ]()
    elif CompilationTarget.is_x86():
        return inlined_assembly[
            "movq %rbp, $0",
            UInt,
            constraints="=r",
            has_side_effect=True,
        ]()
    else:
        return UInt(0)


@fieldwise_init
struct _FpWalkResult(Defaultable, TrivialRegisterPassable):
    var fiber_frames: Int
    var caller_frames: Int
    var hit_expected: Bool
    var exit_fp: UInt
    var exit_lr: UInt

    def __init__(out self):
        self.fiber_frames = 0
        self.caller_frames = 0
        self.hit_expected = False
        self.exit_fp = 0
        self.exit_lr = 0


@inline(.never)
def _walk_fp_chain(
    fiber_bottom: UInt,
    fiber_top: UInt,
    caller_stack_lo: UInt,
    caller_stack_hi: UInt,
    expected_caller_fp: UInt,
) -> _FpWalkResult:
    """Walks the hardware frame-pointer chain from inside a running fiber.

    Returns `(fiber_frames, caller_frames, hit_expected_caller_fp, exit_fp, exit_lr)`.
    """
    var cur_fp = _read_current_fp()
    var fiber_frames = 0
    var caller_frames = 0
    var hit_expected = False
    var exit_fp: UInt = 0
    var exit_lr: UInt = 0
    var in_fiber = True

    for _ in range(64):
        if cur_fp == 0 or (cur_fp & UInt(7)) != 0:
            break
        if in_fiber:
            if cur_fp < fiber_bottom or cur_fp > fiber_top - UInt(16):
                in_fiber = False
            else:
                var rec = MutPointer[UInt, MutUntrackedOrigin](
                    unsafe_from_address=Int(cur_fp)
                )
                var next_fp = rec[unsafe_offset=0]
                var ret_pc = rec[unsafe_offset=1]
                if ret_pc == 0:
                    break
                fiber_frames += 1
                if next_fp == 0:
                    break
                if next_fp < fiber_bottom or next_fp > fiber_top - UInt(16):
                    exit_fp = next_fp
                    exit_lr = ret_pc
                    in_fiber = False
                    cur_fp = next_fp
                    continue
                if next_fp <= cur_fp:
                    break
                cur_fp = next_fp
                continue

        if cur_fp == expected_caller_fp and expected_caller_fp != 0:
            hit_expected = True
        if cur_fp < caller_stack_lo or cur_fp > caller_stack_hi:
            break
        var rec = MutPointer[UInt, MutUntrackedOrigin](
            unsafe_from_address=Int(cur_fp)
        )
        var next_fp = rec[unsafe_offset=0]
        var ret_pc = rec[unsafe_offset=1]
        if ret_pc == 0:
            break
        caller_frames += 1
        if next_fp == expected_caller_fp and expected_caller_fp != 0:
            hit_expected = True
        if next_fp <= cur_fp:
            break
        cur_fp = next_fp

    return _FpWalkResult(
        fiber_frames, caller_frames, hit_expected, exit_fp, exit_lr
    )


struct _FpWalkState(Defaultable, Movable):
    var wait_node_ptr: MutPointer[WaitNode, MutUntrackedOrigin]
    var fiber_bottom: UInt
    var fiber_top: UInt
    var caller_lo_1: UInt
    var caller_hi_1: UInt
    var expected_fp_1: UInt
    var caller_lo_2: UInt
    var caller_hi_2: UInt
    var expected_fp_2: UInt
    var res1: _FpWalkResult
    var res2: _FpWalkResult

    def __init__(
        out self,
        wait_node_ptr: MutPointer[WaitNode, MutUntrackedOrigin],
    ):
        self.wait_node_ptr = wait_node_ptr
        self.fiber_bottom = 0
        self.fiber_top = 0
        self.caller_lo_1 = 0
        self.caller_hi_1 = 0
        self.expected_fp_1 = 0
        self.caller_lo_2 = 0
        self.caller_hi_2 = 0
        self.expected_fp_2 = 0
        self.res1 = _FpWalkResult()
        self.res2 = _FpWalkResult()

    def __init__(out self):
        self.wait_node_ptr = MutPointer[WaitNode, MutUntrackedOrigin](
            unsafe_from_address=8
        )
        self.fiber_bottom = 0
        self.fiber_top = 0
        self.caller_lo_1 = 0
        self.caller_hi_1 = 0
        self.expected_fp_1 = 0
        self.caller_lo_2 = 0
        self.caller_hi_2 = 0
        self.expected_fp_2 = 0
        self.res1 = _FpWalkResult()
        self.res2 = _FpWalkResult()


def _fp_walk_resume_cb(
    node_ptr: MutPointer[WaitNode, MutUntrackedOrigin],
    mut worker: WorkerHandle,
):
    if case .some(f_raw) = node_ptr[].fiber_ctx:
        var f = f_raw.unsafe_bitcast[Fiber]()
        if f[].state == FIBER_SUSPENDED:
            f[].state = FIBER_READY
            worker.push_lifo(f[].header_ptr())


def _fp_walk_fiber_entry(
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    raw_arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var io = io_opaque.unsafe_bitcast[FiberIo[SimProactor]]()
    var st = raw_arg.unsafe_bitcast[_FpWalkState]()
    if case .some(fib) = io[]._fiber:
        st[].fiber_bottom = fib[].stack[].stack_bottom()
        st[].fiber_top = fib[].stack[].stack_top()
    st[].res1 = _walk_fp_chain(
        st[].fiber_bottom,
        st[].fiber_top,
        st[].caller_lo_1,
        st[].caller_hi_1,
        st[].expected_fp_1,
    )
    if case .some(f) = io[]._fiber:
        st[].wait_node_ptr[].resume_fn = _fp_walk_resume_cb
        st[].wait_node_ptr[].fiber_ctx = Optional(f.unsafe_bitcast[NoneType]())
        fiber_suspend(f, st[].wait_node_ptr)
    st[].res2 = _walk_fp_chain(
        st[].fiber_bottom,
        st[].fiber_top,
        st[].caller_lo_2,
        st[].caller_hi_2,
        st[].expected_fp_2,
    )


@inline(.never)
def _drive_tick_from_caller_a(
    mut exec: FiberExecutor[SimProactor],
    st_ptr: MutPointer[_FpWalkState, MutUntrackedOrigin],
):
    var anchor: UInt64 = 0
    var anchor_addr = UInt(Int(Pointer(to=anchor)))
    st_ptr[].caller_lo_1 = anchor_addr - UInt(65536) if anchor_addr > UInt(
        65536
    ) else UInt(4096)
    st_ptr[].caller_hi_1 = anchor_addr + UInt(65536)
    st_ptr[].expected_fp_1 = _read_current_fp()
    _ = anchor
    _ = exec.run_one_tick()


@inline(.never)
def _drive_tick_from_caller_b(
    mut exec: FiberExecutor[SimProactor],
    st_ptr: MutPointer[_FpWalkState, MutUntrackedOrigin],
):
    # Extra stack pad so caller B's FP is distinct from caller A's FP!
    var pad = Array[UInt64, 16](fill=UInt64(0))
    var anchor_addr = UInt(Int(Pointer(to=pad)))
    st_ptr[].caller_lo_2 = anchor_addr - UInt(65536) if anchor_addr > UInt(
        65536
    ) else UInt(4096)
    st_ptr[].caller_hi_2 = anchor_addr + UInt(65536)
    st_ptr[].expected_fp_2 = _read_current_fp()
    _ = pad
    exec.run_until_idle()


def test_w2_12_8_link_caller_fp_continuous_unwind_fiber_executor() raises:
    """Gap 12.8: verifies `PERNO_FIBER_LINK_CALLER_FP` defaults to `False`
    (preserving 0-sentinel termination) and, when `-D PERNO_FIBER_LINK_CALLER_FP=1`,
    stitches the fiber's root frame record on both entry and resume so FP walks
    traverse seamlessly from inside the fiber into the live caller stack."""
    assert_equal(link_caller_fp_enabled(), PERNO_FIBER_LINK_CALLER_FP)

    var sim = SimProactor(seed=UInt64(128))
    var exec = FiberExecutor(sim)
    var wn = WaitNode()
    var wn_ptr = Pointer(to=wn).unsafe_origin_cast[MutUntrackedOrigin]()
    var st = _FpWalkState(wn_ptr)
    var st_ptr = Pointer(to=st).unsafe_origin_cast[MutUntrackedOrigin]()
    _ = exec.spawn_fiber(
        _fp_walk_fiber_entry, st_ptr.unsafe_bitcast[NoneType]()
    )

    _drive_tick_from_caller_a(exec, st_ptr)
    assert_equal(exec.active_fibers, 1)
    wn.notify_done(exec._wh, Int64(1), Int32(0))
    _drive_tick_from_caller_b(exec, st_ptr)
    assert_equal(exec.active_fibers, 0)

    comptime if PERNO_FIBER_LINK_CALLER_FP:
        assert_true(st.res1.fiber_frames >= 1)
        assert_true(st.res2.fiber_frames >= 1)
        # Both initial entry (caller A) and post-yield resume (caller B) must
        # stitch across the fiber boundary with a non-zero caller return PC!
        assert_true(
            st.res1.exit_fp != 0 and st.res1.exit_lr != 0,
            "entry FP walk must cross into non-zero caller (fp, lr)",
        )
        assert_true(
            st.res2.exit_fp != 0 and st.res2.exit_lr != 0,
            "resumed FP walk must cross into non-zero caller (fp, lr)",
        )
        var fp_a_valid = (
            st.expected_fp_1 >= st.caller_lo_1
            and st.expected_fp_1 <= st.caller_hi_1
        )
        var fp_b_valid = (
            st.expected_fp_2 >= st.caller_lo_2
            and st.expected_fp_2 <= st.caller_hi_2
        )
        if fp_a_valid:
            assert_true(
                st.res1.hit_expected,
                "entry FP walk must traverse caller A stack frame",
            )
        if fp_b_valid:
            assert_true(
                st.res2.hit_expected,
                "resumed FP walk must traverse caller B stack frame",
            )
    else:
        assert_equal(
            st.res1.caller_frames,
            0,
            "default PERNO_FIBER_LINK_CALLER_FP=False must stop at 0-sentinel",
        )
        assert_equal(st.res1.exit_fp, UInt(0))
        assert_equal(st.res2.caller_frames, 0)
        assert_equal(st.res2.exit_fp, UInt(0))

    _ = st
    _ = wn
    _ = exec^
    _ = sim^


@fieldwise_init
struct _DirectFpWalkArg(TrivialRegisterPassable):
    var main_ctx: MutPointer[FiberContext, MutUntrackedOrigin]
    var fiber_bottom: UInt
    var fiber_top: UInt
    var caller_lo: UInt
    var caller_hi: UInt
    var expected_caller_fp: UInt
    var res: _FpWalkResult


def _direct_fp_walk_entry(raw: MutOpaquePointer[MutUntrackedOrigin]):
    var a = raw.unsafe_bitcast[_DirectFpWalkArg]()
    a[].res = _walk_fp_chain(
        a[].fiber_bottom,
        a[].fiber_top,
        a[].caller_lo,
        a[].caller_hi,
        a[].expected_caller_fp,
    )
    restore_context(a[].main_ctx)


@inline(.never)
def _call_direct_fp_walk(
    m_ptr: MutPointer[FiberContext, MutUntrackedOrigin],
    stack_top: UInt,
    mut arg: _DirectFpWalkArg,
):
    var anchor: UInt64 = 0
    var anchor_addr = UInt(Int(Pointer(to=anchor)))
    arg.caller_lo = anchor_addr - UInt(65536) if anchor_addr > UInt(
        65536
    ) else UInt(4096)
    arg.caller_hi = anchor_addr + UInt(65536)
    arg.expected_caller_fp = _read_current_fp()
    _ = anchor
    enter_new_fiber(
        m_ptr,
        UInt64(stack_top),
        _direct_fp_walk_entry,
        Pointer(to=arg)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )


def test_w2_12_8_link_caller_fp_enter_new_fiber_direct() raises:
    """Gap 12.8: verifies `enter_new_fiber` stitches `(caller_fp, caller_lr)`
    under `-D PERNO_FIBER_LINK_CALLER_FP=1` (and preserves 0-sentinel by default).
    """
    if asan_fiber_hooks_enabled():
        return

    var stack = _AlignedStack(65536)
    var main_ctx = FiberContext()
    var m_ptr = Pointer(to=main_ctx).unsafe_origin_cast[MutUntrackedOrigin]()
    var f_bot = UInt(Int(stack._alloc.unsafe_ptr()))
    var f_top = stack.top()
    var arg = _DirectFpWalkArg(
        m_ptr,
        f_bot,
        f_top,
        UInt(0),
        UInt(0),
        UInt(0),
        _FpWalkResult(),
    )
    _call_direct_fp_walk(m_ptr, f_top, arg)

    comptime if PERNO_FIBER_LINK_CALLER_FP:
        assert_true(arg.res.fiber_frames >= 1)
        assert_true(
            arg.res.exit_fp != 0 and arg.res.exit_lr != 0,
            "enter_new_fiber FP walk must cross into non-zero caller (fp, lr)",
        )
        var fp_valid = (
            arg.expected_caller_fp >= arg.caller_lo
            and arg.expected_caller_fp <= arg.caller_hi
        )
        if fp_valid:
            assert_true(
                arg.res.hit_expected,
                "enter_new_fiber FP walk must reach caller stack frame",
            )
    else:
        assert_equal(arg.res.caller_frames, 0)
        assert_equal(arg.res.exit_fp, UInt(0))
    _ = stack
    _ = arg
    _ = main_ctx


struct _P11PollState(Defaultable, not Movable):
    var polls: Atomic[Int]
    var target: Int
    var pending: Atomic[UInt8]
    var wait_node: Optional[MutPointer[WaitNode, MutUntrackedOrigin]]
    var stop_flag: Optional[MutPointer[Atomic[UInt8], MutUntrackedOrigin]]

    def __init__(out self):
        self.polls = Atomic[Int](0)
        self.target = 2
        self.pending = Atomic[UInt8](UInt8(1))
        self.wait_node = None
        self.stop_flag = None


def _p11_has_pending_cb(ctx: MutOpaquePointer[MutUntrackedOrigin]) -> Bool:
    return (
        ctx.unsafe_bitcast[_P11PollState]()[].pending.load[
            ordering=Ordering.acquire
        ]()
        != 0
    )


def _p11_poll_cb(
    ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
) -> Int:
    var st = ctx.unsafe_bitcast[_P11PollState]()
    if st[].pending.load[ordering=Ordering.acquire]() == 0:
        return 0
    var n = st[].polls.fetch_add[ordering=Ordering.acquire_release](1) + 1
    if n >= st[].target:
        st[].pending.store[ordering=Ordering.release](UInt8(0))
        if case .some(wn) = st[].wait_node:
            wn[].notify_done(worker, Int64(n), Int32(0))
        if case .some(sf) = st[].stop_flag:
            sf[].store[ordering=Ordering.release](UInt8(1))
        return 1
    return 0


struct _P11PollSenderOp[R: Receiver](not Movable, OperationState):
    var _st: MutPointer[_P11PollState, MutUntrackedOrigin]
    var _wn: WaitNode
    var _recv: MaybeUninit[Self.R]
    var _has_recv: Bool

    def __init__(
        out self,
        st: MutPointer[_P11PollState, MutUntrackedOrigin],
        var recv: Self.R,
    ):
        self._st = st
        self._wn = WaitNode()
        self._recv = MaybeUninit[Self.R](recv^)
        self._has_recv = True

    @staticmethod
    def _on_resume(
        wn: MutPointer[WaitNode, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var sp = wn[].fiber_ctx.value().unsafe_bitcast[Self]()
        if sp[]._has_recv:
            sp[]._has_recv = False
            var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
            r^.set_value(worker, Int(wn[].result))

    def start(mut self, mut worker: WorkerHandle):
        var sp = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        sp[]._wn.reset(
            Self._on_resume,
            Optional(sp.unsafe_bitcast[NoneType]()),
        )
        sp[]._st[].wait_node = Optional(
            Pointer(to=sp[]._wn).unsafe_origin_cast[MutUntrackedOrigin]()
        )

    def __deinit__(deinit self):
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()


struct _P11PollSender(Deinitable, Sender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = _P11PollSenderOp[R]

    var _st: MutPointer[_P11PollState, MutUntrackedOrigin]

    def __init__(out self, st: MutPointer[_P11PollState, MutUntrackedOrigin]):
        self._st = st

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._st, receiver^)


struct _P11RunLoopArgs:
    var shard: MutPointer[CoreShard[DefaultProactor], MutUntrackedOrigin]
    var stop_flag: MutPointer[Atomic[UInt8], MutUntrackedOrigin]

    def __init__(
        out self,
        shard: MutPointer[CoreShard[DefaultProactor], MutUntrackedOrigin],
        stop_flag: MutPointer[Atomic[UInt8], MutUntrackedOrigin],
    ):
        self.shard = shard
        self.stop_flag = stop_flag


def _p11_run_loop_thread(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_P11RunLoopArgs]()
    a[].shard[].run_loop(a[].stop_flag[])
    return arg


def test_p1_1_tick_poll_hook_deadline_clamping_all_park_paths() raises:
    """P1-1: `CoreShard.clamp_poll_deadline` clamps park deadlines consistently
    across `dekker_park_and_poll`, `block_on`, `run_loop`, and `FiberExecutor`
    so poll-only hooks never hang when no `TimingWheel` timer is armed.
    """
    var shard = CoreShard[DefaultProactor]()
    var st = _P11PollState()
    var st_ptr = Pointer(to=st).unsafe_origin_cast[MutUntrackedOrigin]()
    shard.set_tick_poll_hook(
        TickPollHook(
            _p11_poll_cb,
            Optional(st_ptr.unsafe_bitcast[NoneType]()),
            pending_poll_interval_ns=UInt64(1_000_000),
            has_pending_fn=Optional[TickPendingFn](_p11_has_pending_cb),
        )
    )

    # 1. Direct clamp_poll_deadline invariants on live shard vs SimProactor
    assert_equal(shard.clamp_poll_deadline(None).or_else(0), UInt64(1_000_000))
    assert_equal(
        shard.clamp_poll_deadline(Optional(UInt64(5_000_000))).or_else(0),
        UInt64(1_000_000),
    )
    assert_equal(
        shard.clamp_poll_deadline(Optional(UInt64(250_000))).or_else(0),
        UInt64(250_000),
    )
    st.pending.store[ordering=Ordering.release](UInt8(0))
    assert_true(shard.clamp_poll_deadline(None) is None)

    var sim_shard = CoreShard[SimProactor]()
    st.pending.store[ordering=Ordering.release](UInt8(1))
    sim_shard.set_tick_poll_hook(
        TickPollHook(
            _p11_poll_cb,
            Optional(st_ptr.unsafe_bitcast[NoneType]()),
            pending_poll_interval_ns=UInt64(1_000_000),
            has_pending_fn=Optional[TickPendingFn](_p11_has_pending_cb),
        )
    )
    assert_true(sim_shard.clamp_poll_deadline(None) is None)
    _ = sim_shard^

    # 2. CoreShard.block_on with NO TimingWheel timer completes via poll-only hook
    st.polls.store[ordering=Ordering.release](0)
    st.target = 3
    st.pending.store[ordering=Ordering.release](UInt8(1))
    assert_equal(shard.active_timers(), 0)
    var got_block_on = shard.block_on(_P11PollSender(st_ptr))
    assert_equal(got_block_on, 3)

    # 3. FiberExecutor(shard) (`_exec_shard_park_and_poll`) with NO timer
    var exec = FiberExecutor(shard)
    st.polls.store[ordering=Ordering.release](0)
    st.target = 3
    st.wait_node = None
    st.pending.store[ordering=Ordering.release](UInt8(1))

    def _poll_fiber(
        mut io: FiberIo[DefaultProactor],
    ) raises {imm st_ptr} -> Int:
        return io.async_op(_P11PollSender(st_ptr))

    var got_fiber = exec.run_fiber(_poll_fiber)
    assert_equal(got_fiber, 3)
    _ = exec^

    # 4. CoreShard.run_loop with NO timer wakes via clamped poll-only hook
    var loop_shard = CoreShard[DefaultProactor]()
    var loop_st = _P11PollState()
    var stop_flag = Atomic[UInt8](UInt8(0))
    loop_st.target = 3
    loop_st.stop_flag = Optional(
        Pointer(to=stop_flag).unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var loop_st_ptr = Pointer(to=loop_st).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    loop_shard.set_tick_poll_hook(
        TickPollHook(
            _p11_poll_cb,
            Optional(loop_st_ptr.unsafe_bitcast[NoneType]()),
            pending_poll_interval_ns=UInt64(1_000_000),
            has_pending_fn=Optional[TickPendingFn](_p11_has_pending_cb),
        )
    )
    var rl_args = _P11RunLoopArgs(
        Pointer(to=loop_shard).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=stop_flag).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var th = Thread.spawn(
        _p11_run_loop_thread,
        Pointer(to=rl_args)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    _ = th.join()
    assert_equal(stop_flag.load[ordering=Ordering.acquire](), UInt8(1))
    assert_true(loop_st.polls.load[ordering=Ordering.acquire]() >= 3)
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](Pointer(to=rl_args).unsafe_bitcast[NoneType]())
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](Pointer(to=loop_st).unsafe_bitcast[NoneType]())
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](Pointer(to=stop_flag).unsafe_bitcast[NoneType]())
    _ = loop_shard^
    _ = st
    _ = shard^


def test_p1_2_fiber_io_now_ns_uses_calibrated_clock() raises:
    """P1-2: `FiberIo.io_now_ns()` reads the shard's `CalibratedClock` on live
    backends instead of OS `CLOCK_MONOTONIC`, matching `CoreShard.cal_clock`
    epoch and advancing monotonically across sleeps.
    """
    var shard = CoreShard[DefaultProactor]()
    var exec = FiberExecutor(shard)
    var shard_clk = shard.cal_clock

    def _clock_fiber(
        mut io: FiberIo[DefaultProactor],
    ) raises {imm shard_clk} -> Tuple[UInt64, UInt64]:
        var ref0 = shard_clk.now_ns()
        var t0 = io.io_now_ns()
        assert_true(t0 > 0)
        var skew = (t0 - ref0) if t0 >= ref0 else (ref0 - t0)
        # Same CalibratedClock epoch: skew must be sub-50ms (typically < 1 us).
        assert_true(
            skew < UInt64(50_000_000),
            String(t"FiberIo.io_now_ns epoch skew too large: {skew} ns"),
        )
        var prev = t0
        for _ in range(1000):
            var cur = io.io_now_ns()
            assert_true(cur >= prev)
            prev = cur
        io.io_sleep_ns(UInt64(2_000_000))
        var t1 = io.io_now_ns()
        return (t0, t1)

    var times = exec.run_fiber(_clock_fiber)
    assert_true(times[1] > times[0])
    assert_true(times[1] - times[0] >= UInt64(1_000_000))
    _ = exec^
    _ = shard^


struct _P13LateAsyncOp[R: Receiver](not Movable, OperationState):
    var _recv: MaybeUninit[Self.R]
    var _has_recv: Bool
    var _out_ptr: MutPointer[
        Optional[MutPointer[Self, MutUntrackedOrigin]], MutUntrackedOrigin
    ]

    def __init__(
        out self,
        out_ptr: MutPointer[
            Optional[MutPointer[Self, MutUntrackedOrigin]], MutUntrackedOrigin
        ],
        var recv: Self.R,
    ):
        self._recv = MaybeUninit[Self.R](recv^)
        self._has_recv = True
        self._out_ptr = out_ptr

    def start(mut self, mut worker: WorkerHandle):
        var sp = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        sp[]._out_ptr[] = Optional(sp)

    def complete_late(mut self, mut worker: WorkerHandle):
        if self._has_recv:
            self._has_recv = False
            var r = self._recv.unsafe_ptr().unsafe_take_pointee()
            r^.set_stopped(worker)

    def __deinit__(deinit self):
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()


struct _P13LateAsyncSender(Deinitable, Sender, StopAwareSender):
    """Test `StopAwareSender` that intentionally ignores `StopToken` so a
    suspended fiber reaches Phase 3 `active_async_wait` quarantine in `__deinit__`.
    """

    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = _P13LateAsyncOp[R]

    var _slot: MutPointer[
        Optional[MutOpaquePointer[MutUntrackedOrigin]], MutUntrackedOrigin
    ]
    var _complete_fn: MutPointer[
        Optional[
            def(
                MutOpaquePointer[MutUntrackedOrigin], mut WorkerHandle
            ) thin -> None
        ],
        MutUntrackedOrigin,
    ]

    def __init__(
        out self,
        slot: MutPointer[
            Optional[MutOpaquePointer[MutUntrackedOrigin]], MutUntrackedOrigin
        ],
        complete_fn: MutPointer[
            Optional[
                def(
                    MutOpaquePointer[MutUntrackedOrigin], mut WorkerHandle
                ) thin -> None
            ],
            MutUntrackedOrigin,
        ],
    ):
        self._slot = slot
        self._complete_fn = complete_fn

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        comptime _FinishFn = def(
            MutOpaquePointer[MutUntrackedOrigin], mut WorkerHandle
        ) thin -> None

        def _finish_erased(
            raw: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
        ):
            raw.unsafe_bitcast[_P13LateAsyncOp[R]]()[].complete_late(worker)

        self._complete_fn[] = Optional[_FinishFn](_finish_erased)
        op = Self.OpState[R](
            self._slot.unsafe_bitcast[
                Optional[MutPointer[_P13LateAsyncOp[R], MutUntrackedOrigin]]
            ](),
            receiver^,
        )


struct _P13EntryArg:
    var op_slot_ptr: MutPointer[
        Optional[MutOpaquePointer[MutUntrackedOrigin]], MutUntrackedOrigin
    ]
    var finish_fn_ptr: MutPointer[
        Optional[
            def(
                MutOpaquePointer[MutUntrackedOrigin], mut WorkerHandle
            ) thin -> None
        ],
        MutUntrackedOrigin,
    ]

    def __init__(
        out self,
        op_slot_ptr: MutPointer[
            Optional[MutOpaquePointer[MutUntrackedOrigin]], MutUntrackedOrigin
        ],
        finish_fn_ptr: MutPointer[
            Optional[
                def(
                    MutOpaquePointer[MutUntrackedOrigin], mut WorkerHandle
                ) thin -> None
            ],
            MutUntrackedOrigin,
        ],
    ):
        self.op_slot_ptr = op_slot_ptr
        self.finish_fn_ptr = finish_fn_ptr


def _p13_abandoned_async_entry(
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var io = io_opaque.unsafe_bitcast[FiberIo[SimProactor]]()
    var a = arg.unsafe_bitcast[_P13EntryArg]()
    try:
        # Complete an earlier direct io_wait first so `io_wait_init == True`
        # with `io_wait.header.state == DONE`, verifying Phase 3 quarantines on
        # `active_async_wait` instead of the stale already-DONE `io_wait`!
        io[].io_sleep_ns(UInt64(1))
        _ = io[].async_op(
            _P13LateAsyncSender(a[].op_slot_ptr, a[].finish_fn_ptr)
        )
    except:
        pass


def test_p1_3_abandoned_fiber_active_async_wait_quarantine_and_counters() raises:
    """P1-3: `FiberExecutor.__deinit__` quarantines suspended fibers whose
    `active_async_wait` remains in flight (preventing premature stack release
    or permanent mmap leak) and records `abandoned_fibers` /
    `abandoned_fibers_quarantined` on the owning `CoreShard`.
    """
    var shard = CoreShard[SimProactor]()
    var op_slot: Optional[MutOpaquePointer[MutUntrackedOrigin]] = None
    var finish_fn: Optional[
        def(MutOpaquePointer[MutUntrackedOrigin], mut WorkerHandle) thin -> None
    ] = None
    var entry_arg = _P13EntryArg(
        Pointer(to=op_slot).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=finish_fn).unsafe_origin_cast[MutUntrackedOrigin](),
    )

    var exec = FiberExecutor(shard)
    _ = exec.spawn_fiber(
        _p13_abandoned_async_entry,
        Pointer(to=entry_arg)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    # Drive until fiber completes io_sleep_ns(1), enters `_P13LateAsyncSender`, and suspends.
    for _ in range(16):
        _ = exec.run_one_tick()
        if Bool(op_slot):
            break
        shard.proactor_ref().virtual_now_ns += UInt64(1_000_000)
        _ = shard.run_one_tick()
    assert_true(
        Bool(op_slot), "abandoned fiber must suspend in active_async_wait"
    )

    # Force teardown while `active_async_wait` is still pending!
    _ = exec^

    assert_equal(shard.abandoned_fibers(), UInt64(1))
    assert_equal(shard.abandoned_fibers_quarantined(), UInt64(1))
    assert_equal(shard.quarantine_depth(), 1)
    # Reaping before completion must NOT prematurely free the quarantined stack.
    assert_equal(shard.quarantine.reap(), 0)
    assert_equal(shard.quarantine_depth(), 1)

    # Complete the late op -> marks WaitNode.header DONE -> quarantine reaps cleanly!
    var wh = shard.worker_handle()
    if case .some(raw) = op_slot:
        if case .some(fn_cb) = finish_fn:
            fn_cb(raw, wh)
    assert_equal(shard.quarantine.reap(), 1)
    assert_equal(shard.quarantine_depth(), 0)
    _ = entry_arg
    _ = shard^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
