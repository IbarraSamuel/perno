"""Layer 1 FiberContext and context-switch engine (`pop.inline_asm` + `.s` CFI oracle).

Locked Decision 2 (LD-2):
  - Default path (`PERNO_FIBER_USE_ASM_ORACLE == False`): pure-Mojo `@inline(.never)`
    `__mlir_op.pop.inline_asm` with explicit register pinning (`{rdi},{rsi}` on
    x86_64 SysV; `{x0},{x1}` on ARM64), `"memory"` clobber, saving `d8`–`d15` on
    ARM64, and NEVER touching `x18`. On ARM64 at `-O1`+ (without ASan), uses a
    zero-prologue naked direct-`ret` sequence (`isStackAligned=False`, no `~{x30}`
    clobber, no `adr`/`br x9` RAS-mispredicting indirect jump) matching `.s` oracle
    performance (~8 ns/switch); falls back to frame-safe `adr`/`br` at `-O0`/ASan.
  - Oracle / fallback path (`-D PERNO_FIBER_USE_ASM_ORACLE=1`): `external_call`
    to `perno_fiber_switch` (`_perno_fiber_switch` on Darwin Mach-O) and
    `perno_fiber_trampoline` from `perno/fiber/asm/*.s` with full `.cfi_*` DWARF
    unwind metadata.
"""

from std.collections.string.string_span import _get_kgen_string
from std.ffi import external_call
from std.memory import MutOpaquePointer, MutPointer, Pointer
from std.sys import (
    CompilationTarget,
    align_of,
    inlined_assembly,
    llvm_intrinsic,
    size_of,
)
from std.sys.compile import OptimizationLevel, SanitizeAddress
from std.sys.defines import get_defined_bool


comptime PERNO_FIBER_USE_ASM_ORACLE: Bool = get_defined_bool[
    "PERNO_FIBER_USE_ASM_ORACLE", False
]()

# At -O1/-O2/-O3 without ASan, LLVM emits zero prologue/epilogue for
# `@inline(.never)` switch primitives when `isStackAligned=False` and no
# callee-saved register or `x30` is clobbered, allowing direct `ret`/`retq`
# (RAS/RSB-friendly) plus zero-RAS-drift `_enter_new_fiber_impl` /
# `_restore_context_impl`. At -O0 or under ASan, LLVM allocates a stack frame
# before inline asm, so we fall back to the frame-safe label/jump sequence.
comptime _USE_NAKED_SWITCH: Bool = (
    OptimizationLevel.level >= 1 and not SanitizeAddress
)
comptime USE_DIRECT_FIBER_ENTRY: Bool = (
    not PERNO_FIBER_USE_ASM_ORACLE and _USE_NAKED_SWITCH
)

comptime FiberEntryFn = def(MutOpaquePointer[MutUntrackedOrigin]) thin -> None


@inline(.always)
def use_asm_oracle() -> Bool:
    """Returns `True` when `-D PERNO_FIBER_USE_ASM_ORACLE=1` is active."""
    return PERNO_FIBER_USE_ASM_ORACLE


@inline(.nodebug)
def _inline_asm_aligned[
    asm: StaticString,
    *types: AnyType,
    constraints: StaticString,
](*args: *types):
    """Emits `pop.inline_asm` with `isStackAligned=True` (unlike `std.sys.inlined_assembly`).
    """
    var loaded_pack = args.get_loaded_kgen_pack()
    comptime asm_kgen_string = _get_kgen_string[asm]()
    comptime constraints_kgen_string = _get_kgen_string[constraints]()
    __mlir_op.`pop.inline_asm`[
        _type=None,
        assembly=asm_kgen_string,
        constraints=constraints_kgen_string,
        hasSideEffects=True.__mlir_i1__(),
        isStackAligned=True.__mlir_i1__(),
        expandPackOperandIdx=__mlir_attr.`0 : index`,
    ](loaded_pack)


@inline(.nodebug)
def _inline_asm_naked[
    asm: StaticString,
    *types: AnyType,
    constraints: StaticString,
](*args: *types):
    """Emits `pop.inline_asm` with `isStackAligned=False` for zero-prologue ARM64 switch.
    """
    var loaded_pack = args.get_loaded_kgen_pack()
    comptime asm_kgen_string = _get_kgen_string[asm]()
    comptime constraints_kgen_string = _get_kgen_string[constraints]()
    __mlir_op.`pop.inline_asm`[
        _type=None,
        assembly=asm_kgen_string,
        constraints=constraints_kgen_string,
        hasSideEffects=True.__mlir_i1__(),
        isStackAligned=False.__mlir_i1__(),
        expandPackOperandIdx=__mlir_attr.`0 : index`,
    ](loaded_pack)


# ===-----------------------------------------------------------------------===#
# Architecture-Specific FiberContext Layouts (`not Movable` for in-place ptr ABI)
# ===-----------------------------------------------------------------------===#


struct FiberContextX86_64(Defaultable, not Movable):
    """x86_64 SysV ABI callee-saved context (64 bytes, align 8)."""

    var rbx: UInt64  # 0x00
    var rbp: UInt64  # 0x08
    var r12: UInt64  # 0x10
    var r13: UInt64  # 0x18
    var r14: UInt64  # 0x20
    var r15: UInt64  # 0x28
    var rsp: UInt64  # 0x30
    var rip: UInt64  # 0x38

    def __init__(out self):
        self.rbx = 0
        self.rbp = 0
        self.r12 = 0
        self.r13 = 0
        self.r14 = 0
        self.r15 = 0
        self.rsp = 0
        self.rip = 0


struct FiberContextArm64(Defaultable, not Movable):
    """AArch64 (Darwin & Linux) callee-saved context (176 bytes, align 8).

    Stores all 21 callee-saved registers (`x19..x28` [10], `fp`, `lr`, `sp`,
    `d8..d15` [8]) plus an 8B pad at `0x68` so `d8..d15` sit on 16B boundaries.
    Never touches `x18` (Darwin platform register).
    """

    var x19: UInt64  # 0x00
    var x20: UInt64  # 0x08
    var x21: UInt64  # 0x10
    var x22: UInt64  # 0x18
    var x23: UInt64  # 0x20
    var x24: UInt64  # 0x28
    var x25: UInt64  # 0x30
    var x26: UInt64  # 0x38
    var x27: UInt64  # 0x40
    var x28: UInt64  # 0x48
    var fp: UInt64  # 0x50 (x29)
    var lr: UInt64  # 0x58 (x30)
    var sp: UInt64  # 0x60
    var _pad: UInt64  # 0x68
    var d8: UInt64  # 0x70
    var d9: UInt64  # 0x78
    var d10: UInt64  # 0x80
    var d11: UInt64  # 0x88
    var d12: UInt64  # 0x90
    var d13: UInt64  # 0x98
    var d14: UInt64  # 0xa0
    var d15: UInt64  # 0xa8

    def __init__(out self):
        self.x19 = 0
        self.x20 = 0
        self.x21 = 0
        self.x22 = 0
        self.x23 = 0
        self.x24 = 0
        self.x25 = 0
        self.x26 = 0
        self.x27 = 0
        self.x28 = 0
        self.fp = 0
        self.lr = 0
        self.sp = 0
        self._pad = 0
        self.d8 = 0
        self.d9 = 0
        self.d10 = 0
        self.d11 = 0
        self.d12 = 0
        self.d13 = 0
        self.d14 = 0
        self.d15 = 0


comptime FiberContext = (
    FiberContextX86_64 if CompilationTarget.is_x86() else FiberContextArm64
)


# ===-----------------------------------------------------------------------===#
# Pure-Mojo Fiber Entry Trampoline (Default Path) & ASM Oracle Symbol Lookup
# ===-----------------------------------------------------------------------===#


@inline(.never)
def _mojo_fiber_trampoline():
    """Zero-spill entry trampoline matching `.s` oracle register convention.

    On ARM64: `x19 = entry_fn`, `x20 = arg_ptr`, `sp % 16 == 0`.
    On x86_64: `r12 = entry_fn`, `r13 = arg_ptr`, `rsp % 16 == 8`.
    """
    comptime if CompilationTarget.is_arm():
        _inline_asm_naked[
            "mov x0, x20\nbr x19",
            constraints="~{x0},~{memory}",
        ]()
    elif CompilationTarget.is_x86():
        comptime if _USE_NAKED_SWITCH:
            _inline_asm_naked[
                "movq %r13, %rdi\njmpq *%r12",
                constraints="~{rdi},~{memory}",
            ]()
        else:
            _inline_asm_aligned[
                "andq $$-16, %rsp\nmovq %r13, %rdi\ncallq *%r12\nud2",
                constraints="~{rdi},~{memory}",
            ]()


@inline(.always)
def _trampoline_addr() -> UInt64:
    comptime if PERNO_FIBER_USE_ASM_ORACLE:
        comptime if CompilationTarget.is_macos() and CompilationTarget.is_arm():
            return inlined_assembly[
                (
                    "adrp $0, _perno_fiber_trampoline@PAGE\n"
                    "add $0, $0, _perno_fiber_trampoline@PAGEOFF"
                ),
                UInt64,
                constraints="=r",
                has_side_effect=False,
            ]()
        elif CompilationTarget.is_linux() and CompilationTarget.is_arm():
            return inlined_assembly[
                (
                    "adrp $0, :got:perno_fiber_trampoline\n"
                    "ldr $0, [$0, :got_lo12:perno_fiber_trampoline]"
                ),
                UInt64,
                constraints="=r",
                has_side_effect=False,
            ]()
        elif CompilationTarget.is_x86():
            return inlined_assembly[
                "movq perno_fiber_trampoline@GOTPCREL(%rip), $0",
                UInt64,
                constraints="=r",
                has_side_effect=False,
            ]()
        else:
            return 0
    else:
        var tramp: def() thin -> None = _mojo_fiber_trampoline
        return Pointer(to=tramp).unsafe_bitcast[UInt64]()[]


# ===-----------------------------------------------------------------------===#
# Public `init_context` & `switch_context`
# ===-----------------------------------------------------------------------===#


def init_context(
    mut ctx: FiberContext,
    stack_top: UInt,
    entry_fn: FiberEntryFn,
    arg_ptr: MutOpaquePointer[MutUntrackedOrigin],
):
    """Initializes `ctx` in-place to start executing `entry_fn(arg_ptr)` on `stack_top`.

    Requires `stack_top % 16 == 0`.
    """
    var fn_val = entry_fn
    var fn_u64 = Pointer(to=fn_val).unsafe_bitcast[UInt64]()[]
    var arg_u64 = UInt64(Int(arg_ptr))
    var tramp_u64 = _trampoline_addr()
    var aligned_top = UInt64(stack_top & ~UInt(15))

    comptime if CompilationTarget.is_x86():
        var c_ptr = Pointer(to=ctx).unsafe_bitcast[FiberContextX86_64]()
        c_ptr[].rbx = 0
        c_ptr[].rbp = 0
        c_ptr[].r12 = fn_u64
        c_ptr[].r13 = arg_u64
        c_ptr[].r14 = 0
        c_ptr[].r15 = 0
        c_ptr[].rsp = aligned_top - UInt64(
            8
        )  # rsp % 16 == 8 at trampoline entry
        c_ptr[].rip = tramp_u64
    else:
        var c_ptr = Pointer(to=ctx).unsafe_bitcast[FiberContextArm64]()
        c_ptr[].x19 = fn_u64
        c_ptr[].x20 = arg_u64
        c_ptr[].x21 = 0
        c_ptr[].x22 = 0
        c_ptr[].x23 = 0
        c_ptr[].x24 = 0
        c_ptr[].x25 = 0
        c_ptr[].x26 = 0
        c_ptr[].x27 = 0
        c_ptr[].x28 = 0
        c_ptr[].fp = 0
        c_ptr[].lr = tramp_u64
        c_ptr[].sp = aligned_top  # sp % 16 == 0
        c_ptr[]._pad = 0
        c_ptr[].d8 = 0
        c_ptr[].d9 = 0
        c_ptr[].d10 = 0
        c_ptr[].d11 = 0
        c_ptr[].d12 = 0
        c_ptr[].d13 = 0
        c_ptr[].d14 = 0
        c_ptr[].d15 = 0


@inline(.never)
def _switch_context_impl(
    from_ctx: MutPointer[FiberContext, MutUntrackedOrigin],
    to_ctx: MutPointer[FiberContext, MutUntrackedOrigin],
):
    """Non-inlined context-switch kernel (`pop.inline_asm` or `.s` oracle)."""
    comptime if PERNO_FIBER_USE_ASM_ORACLE:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            external_call["perno_fiber_switch", NoneType](from_ctx, to_ctx)
    else:
        comptime if CompilationTarget.is_arm():
            comptime if _USE_NAKED_SWITCH:
                # Zero-prologue AAPCS64 call boundary: x0=from_ctx, x1=to_ctx,
                # x30=caller return PC. Ending with direct `ret` uses the CPU
                # Return Address Stack instead of mispredicting `br x9`.
                _inline_asm_naked[
                    (
                        "stp x19, x20, [x0, #0]\n"
                        "stp x21, x22, [x0, #16]\n"
                        "stp x23, x24, [x0, #32]\n"
                        "stp x25, x26, [x0, #48]\n"
                        "stp x27, x28, [x0, #64]\n"
                        "stp x29, x30, [x0, #80]\n"
                        "mov x9, sp\n"
                        "str x9, [x0, #96]\n"
                        "stp d8, d9, [x0, #112]\n"
                        "stp d10, d11, [x0, #128]\n"
                        "stp d12, d13, [x0, #144]\n"
                        "stp d14, d15, [x0, #160]\n"
                        "ldp x19, x20, [x1, #0]\n"
                        "ldp x21, x22, [x1, #16]\n"
                        "ldp x23, x24, [x1, #32]\n"
                        "ldp x25, x26, [x1, #48]\n"
                        "ldp x27, x28, [x1, #64]\n"
                        "ldp x29, x30, [x1, #80]\n"
                        "ldr x9, [x1, #96]\n"
                        "mov sp, x9\n"
                        "ldp d8, d9, [x1, #112]\n"
                        "ldp d10, d11, [x1, #128]\n"
                        "ldp d12, d13, [x1, #144]\n"
                        "ldp d14, d15, [x1, #160]\n"
                        "ret\n"
                    ),
                    constraints="{x0},{x1},~{x9},~{memory}",
                ](from_ctx, to_ctx)
            else:
                _inline_asm_aligned[
                    (
                        "stp x19, x20, [x0, #0]\n"
                        "stp x21, x22, [x0, #16]\n"
                        "stp x23, x24, [x0, #32]\n"
                        "stp x25, x26, [x0, #48]\n"
                        "stp x27, x28, [x0, #64]\n"
                        "adr x9, 1f\n"
                        "stp x29, x9, [x0, #80]\n"
                        "mov x9, sp\n"
                        "str x9, [x0, #96]\n"
                        "stp d8, d9, [x0, #112]\n"
                        "stp d10, d11, [x0, #128]\n"
                        "stp d12, d13, [x0, #144]\n"
                        "stp d14, d15, [x0, #160]\n"
                        "ldp x19, x20, [x1, #0]\n"
                        "ldp x21, x22, [x1, #16]\n"
                        "ldp x23, x24, [x1, #32]\n"
                        "ldp x25, x26, [x1, #48]\n"
                        "ldp x27, x28, [x1, #64]\n"
                        "ldp x29, x9, [x1, #80]\n"
                        "ldr x10, [x1, #96]\n"
                        "mov sp, x10\n"
                        "ldp d8, d9, [x1, #112]\n"
                        "ldp d10, d11, [x1, #128]\n"
                        "ldp d12, d13, [x1, #144]\n"
                        "ldp d14, d15, [x1, #160]\n"
                        "br x9\n"
                        "1:\n"
                    ),
                    constraints="{x0},{x1},~{x2},~{x3},~{x4},~{x5},~{x6},~{x7},~{x8},~{x9},~{x10},~{x11},~{x12},~{x13},~{x14},~{x15},~{x16},~{x17},~{x30},~{v0},~{v1},~{v2},~{v3},~{v4},~{v5},~{v6},~{v7},~{v16},~{v17},~{v18},~{v19},~{v20},~{v21},~{v22},~{v23},~{v24},~{v25},~{v26},~{v27},~{v28},~{v29},~{v30},~{v31},~{nzcv},~{memory}",
                ](from_ctx, to_ctx)
        elif CompilationTarget.is_x86():
            comptime if _USE_NAKED_SWITCH:
                # Zero-prologue SysV x86_64 call boundary: rdi=from_ctx,
                # rsi=to_ctx, (%rsp)=caller return RIP, %rsp+8=caller 16B stack.
                # Restoring with `pushq 0x38(%rsi); retq` uses the hardware RSB
                # instead of mispredicting indirect `jmpq *%rax`.
                _inline_asm_naked[
                    (
                        "movq %rbx, 0x00(%rdi)\n"
                        "movq %rbp, 0x08(%rdi)\n"
                        "movq %r12, 0x10(%rdi)\n"
                        "movq %r13, 0x18(%rdi)\n"
                        "movq %r14, 0x20(%rdi)\n"
                        "movq %r15, 0x28(%rdi)\n"
                        "leaq 8(%rsp), %rax\n"
                        "movq %rax, 0x30(%rdi)\n"
                        "movq (%rsp), %rax\n"
                        "movq %rax, 0x38(%rdi)\n"
                        "movq 0x00(%rsi), %rbx\n"
                        "movq 0x08(%rsi), %rbp\n"
                        "movq 0x10(%rsi), %r12\n"
                        "movq 0x18(%rsi), %r13\n"
                        "movq 0x20(%rsi), %r14\n"
                        "movq 0x28(%rsi), %r15\n"
                        "movq 0x30(%rsi), %rsp\n"
                        "pushq 0x38(%rsi)\n"
                        "retq\n"
                    ),
                    constraints="{rdi},{rsi},~{rax},~{memory}",
                ](from_ctx, to_ctx)
            else:
                _inline_asm_aligned[
                    (
                        "movq %rbx, 0x00(%rdi)\n"
                        "movq %rbp, 0x08(%rdi)\n"
                        "movq %r12, 0x10(%rdi)\n"
                        "movq %r13, 0x18(%rdi)\n"
                        "movq %r14, 0x20(%rdi)\n"
                        "movq %r15, 0x28(%rdi)\n"
                        "movq %rsp, 0x30(%rdi)\n"
                        "leaq 1f(%rip), %rax\n"
                        "movq %rax, 0x38(%rdi)\n"
                        "movq 0x00(%rsi), %rbx\n"
                        "movq 0x08(%rsi), %rbp\n"
                        "movq 0x10(%rsi), %r12\n"
                        "movq 0x18(%rsi), %r13\n"
                        "movq 0x20(%rsi), %r14\n"
                        "movq 0x28(%rsi), %r15\n"
                        "movq 0x30(%rsi), %rsp\n"
                        "movq 0x38(%rsi), %rax\n"
                        "jmpq *%rax\n"
                        "1:\n"
                    ),
                    constraints="{rdi},{rsi},~{rax},~{rcx},~{rdx},~{r8},~{r9},~{r10},~{r11},~{xmm0},~{xmm1},~{xmm2},~{xmm3},~{xmm4},~{xmm5},~{xmm6},~{xmm7},~{xmm8},~{xmm9},~{xmm10},~{xmm11},~{xmm12},~{xmm13},~{xmm14},~{xmm15},~{flags},~{memory}",
                ](from_ctx, to_ctx)


@inline(.never)
def _enter_new_fiber_impl(
    caller_ctx: MutPointer[FiberContext, MutUntrackedOrigin],
    fiber_sp: UInt64,
    entry_fn: UInt64,
    arg_u64: UInt64,
):
    """Zero-RAS-drift first-entry switch: saves `caller_ctx`, swaps `sp`, and
    jumps directly to `entry_fn(arg_u64)` via `br`/`jmpq` so the caller return
    PC remains matched on the hardware RAS/RSB when the fiber exits via
    `_restore_context_impl`.
    """
    comptime if CompilationTarget.is_arm():
        _inline_asm_naked[
            (
                "stp x19, x20, [x0, #0]\n"
                "stp x21, x22, [x0, #16]\n"
                "stp x23, x24, [x0, #32]\n"
                "stp x25, x26, [x0, #48]\n"
                "stp x27, x28, [x0, #64]\n"
                "stp x29, x30, [x0, #80]\n"
                "mov x9, sp\n"
                "str x9, [x0, #96]\n"
                "stp d8, d9, [x0, #112]\n"
                "stp d10, d11, [x0, #128]\n"
                "stp d12, d13, [x0, #144]\n"
                "stp d14, d15, [x0, #160]\n"
                "mov sp, x1\n"
                "mov x29, #0\n"
                "mov x0, x3\n"
                "br x2\n"
            ),
            constraints="{x0},{x1},{x2},{x3},~{x9},~{memory}",
        ](caller_ctx, fiber_sp, entry_fn, arg_u64)
    elif CompilationTarget.is_x86():
        _inline_asm_naked[
            (
                "movq %rbx, 0x00(%rdi)\n"
                "movq %rbp, 0x08(%rdi)\n"
                "movq %r12, 0x10(%rdi)\n"
                "movq %r13, 0x18(%rdi)\n"
                "movq %r14, 0x20(%rdi)\n"
                "movq %r15, 0x28(%rdi)\n"
                "leaq 8(%rsp), %rax\n"
                "movq %rax, 0x30(%rdi)\n"
                "movq (%rsp), %rax\n"
                "movq %rax, 0x38(%rdi)\n"
                "leaq -8(%rsi), %rsp\n"
                "xorl %ebp, %ebp\n"
                "movq %rcx, %rdi\n"
                "jmpq *%rdx\n"
            ),
            constraints="{rdi},{rsi},{rdx},{rcx},~{rax},~{memory}",
        ](caller_ctx, fiber_sp, entry_fn, arg_u64)


@inline(.never)
def _restore_context_impl(
    to_ctx: MutPointer[FiberContext, MutUntrackedOrigin],
):
    """One-way context restore on fiber exit: skips dead-fiber register saves
    and returns via RAS/RSB-predicted `ret`/`retq`.
    """
    comptime if CompilationTarget.is_arm():
        _inline_asm_naked[
            (
                "ldp x19, x20, [x0, #0]\n"
                "ldp x21, x22, [x0, #16]\n"
                "ldp x23, x24, [x0, #32]\n"
                "ldp x25, x26, [x0, #48]\n"
                "ldp x27, x28, [x0, #64]\n"
                "ldp x29, x30, [x0, #80]\n"
                "ldr x9, [x0, #96]\n"
                "mov sp, x9\n"
                "ldp d8, d9, [x0, #112]\n"
                "ldp d10, d11, [x0, #128]\n"
                "ldp d12, d13, [x0, #144]\n"
                "ldp d14, d15, [x0, #160]\n"
                "ret\n"
            ),
            constraints="{x0},~{x9},~{memory}",
        ](to_ctx)
    elif CompilationTarget.is_x86():
        _inline_asm_naked[
            (
                "movq 0x00(%rdi), %rbx\n"
                "movq 0x08(%rdi), %rbp\n"
                "movq 0x10(%rdi), %r12\n"
                "movq 0x18(%rdi), %r13\n"
                "movq 0x20(%rdi), %r14\n"
                "movq 0x28(%rdi), %r15\n"
                "movq 0x30(%rdi), %rsp\n"
                "pushq 0x38(%rdi)\n"
                "retq\n"
            ),
            constraints="{rdi},~{memory}",
        ](to_ctx)


@inline(.always)
def enter_new_fiber(
    caller_ctx: MutPointer[FiberContext, MutUntrackedOrigin],
    fiber_sp: UInt64,
    entry_fn: FiberEntryFn,
    arg_ptr: MutOpaquePointer[MutUntrackedOrigin],
):
    """Enters a brand-new fiber directly on `fiber_sp` (zero `init_context` stores, zero RAS push).
    """
    var fn_val = entry_fn
    var fn_u64 = Pointer(to=fn_val).unsafe_bitcast[UInt64]()[]
    _enter_new_fiber_impl(caller_ctx, fiber_sp, fn_u64, UInt64(Int(arg_ptr)))


@inline(.always)
def restore_context(
    to_ctx: MutPointer[FiberContext, MutUntrackedOrigin],
):
    """One-way restore back to `to_ctx` on fiber exit (zero dead-fiber saves).
    """
    _restore_context_impl(to_ctx)


@inline(.always)
def switch_context(
    from_ctx: MutPointer[FiberContext, _],
    to_ctx: MutPointer[FiberContext, _],
):
    """Switches execution from `from_ctx` to `to_ctx`."""
    var f_raw = from_ctx.unsafe_origin_cast[MutUntrackedOrigin]()
    var t_raw = to_ctx.unsafe_origin_cast[MutUntrackedOrigin]()
    _switch_context_impl(f_raw, t_raw)


@inline(.always)
def switch_context(mut from_ctx: FiberContext, mut to_ctx: FiberContext):
    """Switches execution from `from_ctx` to `to_ctx` via tracked `mut` refs."""
    switch_context(Pointer(to=from_ctx), Pointer(to=to_ctx))


def verify_fiber_context_abi():
    """Compile-time assertions verifying `FiberContext` ABI layouts."""
    comptime assert size_of[FiberContextX86_64]() == 64
    comptime assert align_of[FiberContextX86_64]() == 8
    comptime assert size_of[FiberContextArm64]() == 176
    comptime assert align_of[FiberContextArm64]() == 8
    comptime if CompilationTarget.is_x86():
        comptime assert size_of[FiberContext]() == 64
        comptime assert align_of[FiberContext]() == 8
    else:
        comptime assert size_of[FiberContext]() == 176
        comptime assert align_of[FiberContext]() == 8
