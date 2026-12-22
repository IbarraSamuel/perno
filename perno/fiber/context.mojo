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
from std.ffi import c_size_t, external_call
from std.memory import (
    ImmOpaquePointer,
    MutOpaquePointer,
    MutPointer,
    Pointer,
)
from std.sys import (
    CompilationTarget,
    align_of,
    inlined_assembly,
    llvm_intrinsic,
    size_of,
)
from std.sys.compile import optimization_level, sanitize_address
from std.sys.defines import get_defined_bool, get_defined_int


comptime PERNO_FIBER_USE_ASM_ORACLE: Bool = get_defined_bool[
    "PERNO_FIBER_USE_ASM_ORACLE", False
]()

# Opt-in preservation of floating-point control words (`FPCR` on ARM64,
# `MXCSR` + x87 `FCW` on x86_64) across fiber context switches. Disabled by
# default for 0 ns overhead on standard context switches.
comptime PERNO_FIBER_SAVE_FP_CTRL: Bool = get_defined_bool[
    "PERNO_FIBER_SAVE_FP_CTRL", False
]()

# Opt-in continuous caller frame-pointer linking (`-D PERNO_FIBER_LINK_CALLER_FP=1`).
# When enabled, stitches each fiber's root frame record `(saved_fp, saved_lr)`
# on entry/resume to the live caller/executor's FP and return PC so sampling
# profilers (`perf`, Apple Instruments, FP walks) unwind seamlessly across
# fiber switches. Strictly 0 ns / 0 extra instructions when False (default).
comptime PERNO_FIBER_LINK_CALLER_FP: Bool = get_defined_bool[
    "PERNO_FIBER_LINK_CALLER_FP", False
]()

# Opt-in build/sanitizer flags that require compiler stack frames or runtime
# instrumentation around inline assembly (disabling zero-prologue naked switch).
comptime PERNO_SANITIZE_THREAD: Bool = (
    get_defined_int["__SANITIZE_THREAD", 0]() != 0
    or get_defined_bool["PERNO_SANITIZE_THREAD", False]()
)
comptime PERNO_SANITIZE_UNDEFINED: Bool = get_defined_bool[
    "PERNO_SANITIZE_UNDEFINED", False
]()
comptime PERNO_FIBER_FRAME_POINTER: Bool = get_defined_bool[
    "PERNO_FIBER_FRAME_POINTER", False
]()
comptime PERNO_FIBER_PAC: Bool = get_defined_bool["PERNO_FIBER_PAC", False]()
comptime PERNO_FIBER_DISABLE_NAKED_SWITCH: Bool = get_defined_bool[
    "PERNO_FIBER_DISABLE_NAKED_SWITCH", False
]()

# At -O1/-O2/-O3 without ASan/TSan/UBSan, frame pointers, ARM64 PAC, or an
# explicit override, LLVM emits zero prologue/epilogue for `@inline(.never)`
# switch primitives when `isStackAligned=False` and no callee-saved register
# or `x30` is clobbered, allowing direct `ret`/`retq` (RAS/RSB-friendly) plus
# zero-RAS-drift `_enter_new_fiber_impl` / `_restore_context_impl`. At -O0 or
# under any sanitizer / frame-pointer / PAC build, LLVM may allocate a stack
# frame or instrument LR before inline asm, so we fall back to the frame-safe
# label/jump sequence (or `.s` CFI oracle).
comptime _USE_NAKED_SWITCH: Bool = (
    optimization_level.level >= 1
    and not sanitize_address
    and get_defined_int["__SANITIZE_THREAD", 0]() == 0
    and not get_defined_bool["PERNO_SANITIZE_THREAD", False]()
    and not get_defined_bool["PERNO_SANITIZE_UNDEFINED", False]()
    and not get_defined_bool["PERNO_FIBER_FRAME_POINTER", False]()
    and not get_defined_bool["PERNO_FIBER_PAC", False]()
    and not get_defined_bool["PERNO_FIBER_DISABLE_NAKED_SWITCH", False]()
)
comptime USE_DIRECT_FIBER_ENTRY: Bool = (
    not PERNO_FIBER_USE_ASM_ORACLE
    and _USE_NAKED_SWITCH
    and not PERNO_FIBER_LINK_CALLER_FP
)

comptime FiberEntryFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin]
) thin -> None


@inline(.always)
def use_asm_oracle() -> Bool:
    """Returns `True` when `-D PERNO_FIBER_USE_ASM_ORACLE=1` is active."""
    return PERNO_FIBER_USE_ASM_ORACLE


@inline(.always)
def save_fp_ctrl() -> Bool:
    """Returns `True` when `-D PERNO_FIBER_SAVE_FP_CTRL=1` is active."""
    return PERNO_FIBER_SAVE_FP_CTRL


@inline(.always)
def link_caller_fp_enabled() -> Bool:
    """Returns `True` when `-D PERNO_FIBER_LINK_CALLER_FP=1` is active."""
    return PERNO_FIBER_LINK_CALLER_FP


@inline(.always)
def naked_switch_enabled() -> Bool:
    """Returns `True` when zero-prologue naked inline-asm switching is active.
    """
    return _USE_NAKED_SWITCH


@inline(.always)
def asan_fiber_hooks_enabled() -> Bool:
    """Returns `True` when AddressSanitizer fiber switch hooks are active."""
    return sanitize_address


@inline(.always)
def asan_start_switch_fiber(
    fake_stack_save: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
    bottom: UInt,
    size: UInt,
):
    """Notifies AddressSanitizer before switching away from the current stack.

    Compiled to 0 instructions when `not sanitize_address`. Pass `None` (`NULL`)
    for `fake_stack_save` when the outgoing fiber is terminating permanently so
    ASan destroys its fake stack without leaking.
    """
    comptime if sanitize_address:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var bot_opt: Optional[
                ImmOpaquePointer[ImmUnsafeUntrackedOrigin]
            ] = (
                Optional(
                    ImmOpaquePointer[ImmUnsafeUntrackedOrigin](
                        unsafe_from_address=Int(bottom)
                    )
                ) if bottom
                != 0 else None
            )
            external_call["__sanitizer_start_switch_fiber", NoneType](
                fake_stack_save,
                bot_opt,
                c_size_t(size),
            )


@inline(.always)
def asan_finish_switch_fiber(
    fake_stack_save: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
    bottom_old: MutPointer[UInt, MutUnsafeUntrackedOrigin],
    size_old: MutPointer[UInt, MutUnsafeUntrackedOrigin],
):
    """Notifies AddressSanitizer immediately after arriving on the target stack.

    Compiled to 0 instructions when `not sanitize_address`. Populates
    `(bottom_old[], size_old[])` with the previous stack's bounds so switching
    back to the OS thread stack passes exact ASan stack extents.
    """
    comptime if sanitize_address:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            external_call["__sanitizer_finish_switch_fiber", NoneType](
                fake_stack_save,
                bottom_old.unsafe_bitcast[NoneType](),
                size_old.unsafe_bitcast[c_size_t](),
            )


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


struct _EmptyFpCtrl(Defaultable, TrivialRegisterPassable):
    def __init__(out self):
        pass


struct _X86FpCtrl(Defaultable, TrivialRegisterPassable):
    var mxcsr: UInt32
    var fcw: UInt16
    var _pad: UInt16

    def __init__(out self):
        self.mxcsr = 0x1F80
        self.fcw = 0x037F
        self._pad = 0


comptime _X86FpCtrlSlot = (
    _X86FpCtrl if PERNO_FIBER_SAVE_FP_CTRL else _EmptyFpCtrl
)


struct _EmptyAsanMeta(Defaultable, TrivialRegisterPassable):
    def __init__(out self):
        pass


struct _AsanFiberMeta(Defaultable, TrivialRegisterPassable):
    """Per-context AddressSanitizer stack bounds & fake-stack save slot."""

    var stack_bottom: UInt
    var stack_size: UInt
    var fake_stack: UInt
    var prev_ctx: UInt

    def __init__(out self):
        self.stack_bottom = 0
        self.stack_size = 0
        self.fake_stack = 0
        self.prev_ctx = 0


comptime _AsanMetaSlot = (
    _AsanFiberMeta if sanitize_address else _EmptyAsanMeta
)


struct _EmptyLinkFpMeta(Defaultable, TrivialRegisterPassable):
    def __init__(out self):
        pass


struct _LinkFpMeta(Defaultable, TrivialRegisterPassable):
    """Stores the address of a fiber's 16-byte root frame record (`0` for OS thread).
    """

    var root_fp_addr: UInt64

    def __init__(out self):
        self.root_fp_addr = 0


comptime _LinkFpMetaSlot = (
    _LinkFpMeta if PERNO_FIBER_LINK_CALLER_FP else _EmptyLinkFpMeta
)
comptime _X86_LINK_FP_OFF: Int = (
    (72 if PERNO_FIBER_SAVE_FP_CTRL else 64) + (32 if sanitize_address else 0)
)
comptime _X86_LINK_FP_OFF_STR: StaticString = (
    "0x68" if (PERNO_FIBER_SAVE_FP_CTRL and sanitize_address) else (
        "0x60" if sanitize_address else (
            "0x48" if PERNO_FIBER_SAVE_FP_CTRL else "0x40"
        )
    )
)
comptime _ARM_LINK_FP_OFF: Int = 176 + (32 if sanitize_address else 0)
comptime _ARM_LINK_FP_OFF_STR: StaticString = (
    "#208" if sanitize_address else "#176"
)


struct FiberContextX86_64(Defaultable, not Movable):
    """SysV x86_64 ABI callee-saved context (64 bytes default; 72 bytes with `PERNO_FIBER_SAVE_FP_CTRL=1`).
    """

    var rbx: UInt64  # 0x00
    var rbp: UInt64  # 0x08
    var r12: UInt64  # 0x10
    var r13: UInt64  # 0x18
    var r14: UInt64  # 0x20
    var r15: UInt64  # 0x28
    var rsp: UInt64  # 0x30
    var rip: UInt64  # 0x38
    var _fp_ctrl: _X86FpCtrlSlot  # 0x40 (0 B unless PERNO_FIBER_SAVE_FP_CTRL)
    var _asan: _AsanMetaSlot  # 0 B unless sanitize_address
    var _link_fp: _LinkFpMetaSlot  # 0 B unless PERNO_FIBER_LINK_CALLER_FP

    def __init__(out self):
        self.rbx = 0
        self.rbp = 0
        self.r12 = 0
        self.r13 = 0
        self.r14 = 0
        self.r15 = 0
        self.rsp = 0
        self.rip = 0
        self._fp_ctrl = _X86FpCtrlSlot()
        self._asan = _AsanMetaSlot()
        self._link_fp = _LinkFpMetaSlot()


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
    var _asan: _AsanMetaSlot  # 0 B unless sanitize_address
    var _link_fp: _LinkFpMetaSlot  # 0 B unless PERNO_FIBER_LINK_CALLER_FP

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
        self._asan = _AsanMetaSlot()
        self._link_fp = _LinkFpMetaSlot()


comptime FiberContext = (
    FiberContextX86_64 if CompilationTarget.is_x86() else FiberContextArm64
)


# ===-----------------------------------------------------------------------===#
# Pure-Mojo Fiber Entry Trampoline (Default Path) & ASM Oracle Symbol Lookup
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _asan_meta_ptr(
    ctx: MutPointer[FiberContext, MutUnsafeUntrackedOrigin],
) -> MutPointer[_AsanFiberMeta, MutUnsafeUntrackedOrigin]:
    comptime assert sanitize_address
    comptime if CompilationTarget.is_x86():
        var c = ctx.unsafe_bitcast[FiberContextX86_64]()
        return (
            Pointer(to=c[]._asan)
            .unsafe_bitcast[_AsanFiberMeta]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
    else:
        var c = ctx.unsafe_bitcast[FiberContextArm64]()
        return (
            Pointer(to=c[]._asan)
            .unsafe_bitcast[_AsanFiberMeta]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )


def _asan_finish_for_ctx(
    ctx: MutPointer[FiberContext, MutUnsafeUntrackedOrigin]
):
    comptime if sanitize_address:
        var meta = _asan_meta_ptr(ctx)
        var old_bot: UInt = 0
        var old_sz: UInt = 0
        var fake_opt: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]] = (
            Optional(
                MutOpaquePointer[MutUnsafeUntrackedOrigin](
                    unsafe_from_address=Int(meta[].fake_stack)
                )
            ) if meta[].fake_stack
            != 0 else None
        )
        asan_finish_switch_fiber(
            fake_opt,
            Pointer(to=old_bot).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            Pointer(to=old_sz).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        )
        meta[].fake_stack = 0
        if meta[].prev_ctx != 0:
            var prev = MutPointer[FiberContext, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(meta[].prev_ctx)
            )
            var pm = _asan_meta_ptr(prev)
            if pm[].stack_bottom == 0 and old_bot != 0:
                pm[].stack_bottom = old_bot
                pm[].stack_size = old_sz
            meta[].prev_ctx = 0


def _asan_entry_finish_trampoline(
    ctx_raw: MutOpaquePointer[MutUnsafeUntrackedOrigin],
):
    comptime if sanitize_address:
        _asan_finish_for_ctx(ctx_raw.unsafe_bitcast[FiberContext]())


@inline(.always)
def _asan_start_for_switch(
    from_ctx: MutPointer[FiberContext, MutUnsafeUntrackedOrigin],
    to_ctx: MutPointer[FiberContext, MutUnsafeUntrackedOrigin],
    exiting: Bool,
):
    comptime if sanitize_address:
        var from_meta = _asan_meta_ptr(from_ctx)
        var to_meta = _asan_meta_ptr(to_ctx)
        to_meta[].prev_ctx = UInt(Int(from_ctx))
        var save_opt: Optional[
            MutOpaquePointer[MutUnsafeUntrackedOrigin]
        ] = None if exiting else Optional(
            Pointer(to=from_meta[].fake_stack)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        asan_start_switch_fiber(
            save_opt, to_meta[].stack_bottom, to_meta[].stack_size
        )


@inline(.always)
def set_context_stack_bounds(
    mut ctx: FiberContext, stack_bottom: UInt, stack_size: UInt
):
    """Records `(stack_bottom, stack_size)` for ASan fiber switching (no-op without ASan).
    """
    comptime if sanitize_address:
        var meta = _asan_meta_ptr(
            Pointer(to=ctx).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        meta[].stack_bottom = stack_bottom
        meta[].stack_size = stack_size


@inline(.always)
def _link_fp_root_addr(
    ctx: MutPointer[FiberContext, MutUnsafeUntrackedOrigin],
) -> UInt64:
    comptime if PERNO_FIBER_LINK_CALLER_FP:
        comptime if CompilationTarget.is_x86():
            return ctx.unsafe_bitcast[
                FiberContextX86_64
            ]()[]._link_fp.root_fp_addr
        else:
            return ctx.unsafe_bitcast[
                FiberContextArm64
            ]()[]._link_fp.root_fp_addr
    else:
        return 0


@inline(.never)
def _mojo_fiber_trampoline():
    """Zero-spill entry trampoline matching `.s` oracle register convention.

    On ARM64: `x19 = entry_fn`, `x20 = arg_ptr`, `sp % 16 == 0`
    (under ASan: `x21 = ctx_ptr`, `x22 = _asan_entry_finish_trampoline`).
    On x86_64: `r12 = entry_fn`, `r13 = arg_ptr`, `rsp % 16 == 8`
    (under ASan: `r14 = ctx_ptr`, `r15 = _asan_entry_finish_trampoline`).
    """
    comptime if CompilationTarget.is_arm():
        comptime if _USE_NAKED_SWITCH:
            comptime if PERNO_FIBER_LINK_CALLER_FP:
                _inline_asm_naked[
                    "adr x30, 1f\nmov x0, x20\nbr x19\n1:\nbrk #0x1",
                    constraints="~{x0},~{memory}",
                ]()
            else:
                _inline_asm_naked[
                    "mov x29, #0\nmov x30, #0\nmov x0, x20\nbr x19",
                    constraints="~{x0},~{memory}",
                ]()
        elif sanitize_address:
            comptime if PERNO_FIBER_LINK_CALLER_FP:
                _inline_asm_aligned[
                    (
                        "adr x9, 1f\n"
                        "stp x29, x9, [sp, #-16]!\n"
                        "mov x29, sp\n"
                        "mov x0, x21\n"
                        "blr x22\n"
                        "mov x0, x20\n"
                        "blr x19\n"
                        "1:\n"
                        "brk #0x1"
                    ),
                    constraints="~{x0},~{x9},~{x30},~{memory}",
                ]()
            else:
                _inline_asm_aligned[
                    (
                        "stp xzr, xzr, [sp, #-16]!\n"
                        "mov x29, sp\n"
                        "mov x0, x21\n"
                        "blr x22\n"
                        "mov x0, x20\n"
                        "blr x19\n"
                        "brk #0x1"
                    ),
                    constraints="~{x0},~{x30},~{memory}",
                ]()
        else:
            comptime if PERNO_FIBER_LINK_CALLER_FP:
                _inline_asm_aligned[
                    (
                        "adr x9, 1f\n"
                        "stp x29, x9, [sp, #-16]!\n"
                        "mov x29, sp\n"
                        "mov x0, x20\n"
                        "blr x19\n"
                        "1:\n"
                        "brk #0x1"
                    ),
                    constraints="~{x0},~{x9},~{x30},~{memory}",
                ]()
            else:
                _inline_asm_aligned[
                    (
                        "stp xzr, xzr, [sp, #-16]!\n"
                        "mov x29, sp\n"
                        "mov x0, x20\n"
                        "blr x19\n"
                        "brk #0x1"
                    ),
                    constraints="~{x0},~{x30},~{memory}",
                ]()
    elif CompilationTarget.is_x86():
        comptime if _USE_NAKED_SWITCH:
            comptime if PERNO_FIBER_LINK_CALLER_FP:
                _inline_asm_naked[
                    (
                        "leaq 1f(%rip), %rax\n"
                        "movq %rax, (%rsp)\n"
                        "movq %r13, %rdi\n"
                        "jmpq *%r12\n"
                        "1:\n"
                        "ud2"
                    ),
                    constraints="~{rax},~{rdi},~{memory}",
                ]()
            else:
                _inline_asm_naked[
                    "movq %r13, %rdi\njmpq *%r12",
                    constraints="~{rdi},~{memory}",
                ]()
        elif sanitize_address:
            comptime if PERNO_FIBER_LINK_CALLER_FP:
                _inline_asm_aligned[
                    (
                        "leaq 1f(%rip), %rax\n"
                        "pushq %rax\n"
                        "pushq %rbp\n"
                        "movq %rsp, %rbp\n"
                        "andq $$-16, %rsp\n"
                        "movq %r14, %rdi\n"
                        "callq *%r15\n"
                        "movq %r13, %rdi\n"
                        "callq *%r12\n"
                        "1:\n"
                        "ud2"
                    ),
                    constraints="~{rax},~{rdi},~{memory}",
                ]()
            else:
                _inline_asm_aligned[
                    (
                        "andq $$-16, %rsp\n"
                        "movq %r14, %rdi\n"
                        "callq *%r15\n"
                        "movq %r13, %rdi\n"
                        "callq *%r12\n"
                        "ud2"
                    ),
                    constraints="~{rdi},~{memory}",
                ]()
        else:
            comptime if PERNO_FIBER_LINK_CALLER_FP:
                _inline_asm_aligned[
                    (
                        "leaq 1f(%rip), %rax\n"
                        "pushq %rax\n"
                        "pushq %rbp\n"
                        "movq %rsp, %rbp\n"
                        "andq $$-16, %rsp\n"
                        "movq %r13, %rdi\n"
                        "callq *%r12\n"
                        "1:\n"
                        "ud2"
                    ),
                    constraints="~{rax},~{rdi},~{memory}",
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
            comptime if PERNO_FIBER_LINK_CALLER_FP:
                return inlined_assembly[
                    (
                        "adrp $0, _perno_fiber_trampoline_link_fp@PAGE\n"
                        "add $0, $0, _perno_fiber_trampoline_link_fp@PAGEOFF"
                    ),
                    UInt64,
                    constraints="=r",
                    has_side_effect=False,
                ]()
            else:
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
            comptime if PERNO_FIBER_LINK_CALLER_FP:
                return inlined_assembly[
                    (
                        "adrp $0, :got:perno_fiber_trampoline_link_fp\n"
                        "ldr $0, [$0, :got_lo12:perno_fiber_trampoline_link_fp]"
                    ),
                    UInt64,
                    constraints="=r",
                    has_side_effect=False,
                ]()
            else:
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
            comptime if PERNO_FIBER_LINK_CALLER_FP:
                return inlined_assembly[
                    "movq perno_fiber_trampoline_link_fp@GOTPCREL(%rip), $0",
                    UInt64,
                    constraints="=r",
                    has_side_effect=False,
                ]()
            else:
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
    arg_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    stack_bottom: UInt = 0,
    stack_size: UInt = 0,
):
    """Initializes `ctx` in-place to start executing `entry_fn(arg_ptr)` on `stack_top`.

    Requires `stack_top % 16 == 0`. Optional `(stack_bottom, stack_size)` are
    recorded only when `sanitize_address` is active (0 overhead in normal builds).
    """
    var fn_val = entry_fn
    var fn_u64 = Pointer(to=fn_val).unsafe_bitcast[UInt64]()[]
    var arg_u64 = UInt64(Int(arg_ptr))
    var tramp_u64 = _trampoline_addr()
    var aligned_top = UInt64(stack_top & ~UInt(15))

    comptime if sanitize_address:
        var bot = stack_bottom
        var sz = stack_size
        if sz == 0 and aligned_top >= UInt64(65536):
            bot = UInt(aligned_top) - UInt(65536)
            sz = UInt(65536)
        var meta = _asan_meta_ptr(
            Pointer(to=ctx).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        meta[].stack_bottom = bot
        meta[].stack_size = sz
        meta[].fake_stack = 0
        meta[].prev_ctx = 0

    comptime if CompilationTarget.is_x86():
        var c_ptr = Pointer(to=ctx).unsafe_bitcast[FiberContextX86_64]()
        c_ptr[].rbx = 0
        c_ptr[].rbp = 0
        c_ptr[].r12 = fn_u64
        c_ptr[].r13 = arg_u64
        comptime if sanitize_address:
            var asan_fin: FiberEntryFn = _asan_entry_finish_trampoline
            c_ptr[].r14 = UInt64(Int(Pointer(to=ctx)))
            c_ptr[].r15 = Pointer(to=asan_fin).unsafe_bitcast[UInt64]()[]
        else:
            c_ptr[].r14 = 0
            c_ptr[].r15 = 0
        comptime if PERNO_FIBER_LINK_CALLER_FP:
            if aligned_top >= UInt64(32):
                var root_fp = aligned_top - UInt64(16)
                var fp_rec = MutPointer[UInt64, MutUnsafeUntrackedOrigin](
                    unsafe_from_address=Int(root_fp)
                )
                fp_rec[unsafe_offset=0] = 0
                fp_rec[unsafe_offset=1] = 0
                var root_rsp = aligned_top - UInt64(24)
                MutPointer[UInt64, MutUnsafeUntrackedOrigin](
                    unsafe_from_address=Int(root_rsp)
                )[] = tramp_u64
                c_ptr[].rbp = root_fp
                c_ptr[].rsp = root_rsp
                c_ptr[]._link_fp.root_fp_addr = root_fp
            else:
                var root_rsp = aligned_top - UInt64(8)
                c_ptr[].rsp = root_rsp
                c_ptr[]._link_fp.root_fp_addr = UInt64(0)
        else:
            var root_rsp = aligned_top - UInt64(8)
            if aligned_top >= UInt64(8):
                MutPointer[UInt64, MutUnsafeUntrackedOrigin](
                    unsafe_from_address=Int(root_rsp)
                )[] = UInt64(0)
            c_ptr[].rsp = (
                root_rsp  # rsp % 16 == 8 at trampoline entry, (%rsp) == 0
            )
        c_ptr[].rip = tramp_u64
        comptime if PERNO_FIBER_SAVE_FP_CTRL:
            var fp_ptr = Pointer(to=c_ptr[]._fp_ctrl).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            inlined_assembly[
                "stmxcsr 0($0)\nfnstcw 4($0)",
                NoneType,
                constraints="r,~{memory}",
                has_side_effect=True,
            ](fp_ptr)
    else:
        var c_ptr = Pointer(to=ctx).unsafe_bitcast[FiberContextArm64]()
        c_ptr[].x19 = fn_u64
        c_ptr[].x20 = arg_u64
        comptime if sanitize_address:
            var asan_fin: FiberEntryFn = _asan_entry_finish_trampoline
            c_ptr[].x21 = UInt64(Int(Pointer(to=ctx)))
            c_ptr[].x22 = Pointer(to=asan_fin).unsafe_bitcast[UInt64]()[]
        else:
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
        if aligned_top >= UInt64(16):
            var root_sp = aligned_top - UInt64(16)
            var sentinel = MutPointer[UInt64, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(root_sp)
            )
            sentinel[unsafe_offset=0] = 0
            sentinel[unsafe_offset=1] = 0
            c_ptr[].sp = root_sp  # sp % 16 == 0, [sp] == (0, 0) frame sentinel
            comptime if PERNO_FIBER_LINK_CALLER_FP:
                c_ptr[].fp = root_sp
                c_ptr[]._link_fp.root_fp_addr = root_sp
        else:
            c_ptr[].sp = aligned_top
            comptime if PERNO_FIBER_LINK_CALLER_FP:
                c_ptr[]._link_fp.root_fp_addr = UInt64(0)
        comptime if PERNO_FIBER_SAVE_FP_CTRL:
            c_ptr[]._pad = inlined_assembly[
                "mrs $0, fpcr",
                UInt64,
                constraints="=r",
                has_side_effect=True,
            ]()
        else:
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
    from_ctx: MutPointer[FiberContext, MutUnsafeUntrackedOrigin],
    to_ctx: MutPointer[FiberContext, MutUnsafeUntrackedOrigin],
):
    """Non-inlined context-switch kernel (`pop.inline_asm` or `.s` oracle)."""
    comptime if PERNO_FIBER_USE_ASM_ORACLE:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            comptime if PERNO_FIBER_LINK_CALLER_FP:
                var to_root_fp = _link_fp_root_addr(to_ctx)
                external_call["perno_fiber_switch_link_fp", NoneType](
                    from_ctx, to_ctx, to_root_fp
                )
            else:
                external_call["perno_fiber_switch", NoneType](from_ctx, to_ctx)
    else:
        comptime if CompilationTarget.is_arm():
            comptime if _USE_NAKED_SWITCH:
                # Zero-prologue AAPCS64 call boundary: x0=from_ctx, x1=to_ctx,
                # x30=caller return PC. Ending with direct `ret` uses the CPU
                # Return Address Stack instead of mispredicting `br x9`.
                comptime if PERNO_FIBER_LINK_CALLER_FP:
                    var to_root_fp = _link_fp_root_addr(to_ctx)
                    comptime if PERNO_FIBER_SAVE_FP_CTRL:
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
                                "mrs x9, fpcr\n"
                                "str x9, [x0, #104]\n"
                                "stp d8, d9, [x0, #112]\n"
                                "stp d10, d11, [x0, #128]\n"
                                "stp d12, d13, [x0, #144]\n"
                                "stp d14, d15, [x0, #160]\n"
                                "cbz x2, 1f\n"
                                "stp x29, x30, [x2]\n"
                                "1:\n"
                                "ldp x19, x20, [x1, #0]\n"
                                "ldp x21, x22, [x1, #16]\n"
                                "ldp x23, x24, [x1, #32]\n"
                                "ldp x25, x26, [x1, #48]\n"
                                "ldp x27, x28, [x1, #64]\n"
                                "ldp x29, x30, [x1, #80]\n"
                                "ldr x9, [x1, #96]\n"
                                "mov sp, x9\n"
                                "ldr x9, [x1, #104]\n"
                                "msr fpcr, x9\n"
                                "ldp d8, d9, [x1, #112]\n"
                                "ldp d10, d11, [x1, #128]\n"
                                "ldp d12, d13, [x1, #144]\n"
                                "ldp d14, d15, [x1, #160]\n"
                                "ret\n"
                            ),
                            constraints="{x0},{x1},{x2},~{x9},~{memory}",
                        ](from_ctx, to_ctx, to_root_fp)
                    else:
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
                                "cbz x2, 1f\n"
                                "stp x29, x30, [x2]\n"
                                "1:\n"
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
                            constraints="{x0},{x1},{x2},~{x9},~{memory}",
                        ](from_ctx, to_ctx, to_root_fp)
                else:
                    comptime if PERNO_FIBER_SAVE_FP_CTRL:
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
                                "mrs x9, fpcr\n"
                                "str x9, [x0, #104]\n"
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
                                "ldr x9, [x1, #104]\n"
                                "msr fpcr, x9\n"
                                "ldp d8, d9, [x1, #112]\n"
                                "ldp d10, d11, [x1, #128]\n"
                                "ldp d12, d13, [x1, #144]\n"
                                "ldp d14, d15, [x1, #160]\n"
                                "ret\n"
                            ),
                            constraints="{x0},{x1},~{x9},~{memory}",
                        ](from_ctx, to_ctx)
                    else:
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
                comptime if PERNO_FIBER_LINK_CALLER_FP:
                    var to_root_fp = _link_fp_root_addr(to_ctx)
                    comptime if PERNO_FIBER_SAVE_FP_CTRL:
                        _inline_asm_aligned[
                            (
                                "stp x19, x20, [x0, #0]\n"
                                "stp x21, x22, [x0, #16]\n"
                                "stp x23, x24, [x0, #32]\n"
                                "stp x25, x26, [x0, #48]\n"
                                "stp x27, x28, [x0, #64]\n"
                                "adr x9, 1f\n"
                                "stp x29, x9, [x0, #80]\n"
                                "cbz x2, 2f\n"
                                "stp x29, x9, [x2]\n"
                                "2:\n"
                                "mov x9, sp\n"
                                "str x9, [x0, #96]\n"
                                "mrs x9, fpcr\n"
                                "str x9, [x0, #104]\n"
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
                                "ldr x10, [x1, #104]\n"
                                "msr fpcr, x10\n"
                                "ldp d8, d9, [x1, #112]\n"
                                "ldp d10, d11, [x1, #128]\n"
                                "ldp d12, d13, [x1, #144]\n"
                                "ldp d14, d15, [x1, #160]\n"
                                "mov x30, x9\n"
                                "br x9\n"
                                "1:\n"
                            ),
                            constraints="{x0},{x1},{x2},~{x3},~{x4},~{x5},~{x6},~{x7},~{x8},~{x9},~{x10},~{x11},~{x12},~{x13},~{x14},~{x15},~{x16},~{x17},~{x30},~{v0},~{v1},~{v2},~{v3},~{v4},~{v5},~{v6},~{v7},~{v16},~{v17},~{v18},~{v19},~{v20},~{v21},~{v22},~{v23},~{v24},~{v25},~{v26},~{v27},~{v28},~{v29},~{v30},~{v31},~{nzcv},~{memory}",
                        ](from_ctx, to_ctx, to_root_fp)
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
                                "cbz x2, 2f\n"
                                "stp x29, x9, [x2]\n"
                                "2:\n"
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
                                "mov x30, x9\n"
                                "br x9\n"
                                "1:\n"
                            ),
                            constraints="{x0},{x1},{x2},~{x3},~{x4},~{x5},~{x6},~{x7},~{x8},~{x9},~{x10},~{x11},~{x12},~{x13},~{x14},~{x15},~{x16},~{x17},~{x30},~{v0},~{v1},~{v2},~{v3},~{v4},~{v5},~{v6},~{v7},~{v16},~{v17},~{v18},~{v19},~{v20},~{v21},~{v22},~{v23},~{v24},~{v25},~{v26},~{v27},~{v28},~{v29},~{v30},~{v31},~{nzcv},~{memory}",
                        ](from_ctx, to_ctx, to_root_fp)
                else:
                    comptime if PERNO_FIBER_SAVE_FP_CTRL:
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
                                "mrs x9, fpcr\n"
                                "str x9, [x0, #104]\n"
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
                                "ldr x10, [x1, #104]\n"
                                "msr fpcr, x10\n"
                                "ldp d8, d9, [x1, #112]\n"
                                "ldp d10, d11, [x1, #128]\n"
                                "ldp d12, d13, [x1, #144]\n"
                                "ldp d14, d15, [x1, #160]\n"
                                "br x9\n"
                                "1:\n"
                            ),
                            constraints="{x0},{x1},~{x2},~{x3},~{x4},~{x5},~{x6},~{x7},~{x8},~{x9},~{x10},~{x11},~{x12},~{x13},~{x14},~{x15},~{x16},~{x17},~{x30},~{v0},~{v1},~{v2},~{v3},~{v4},~{v5},~{v6},~{v7},~{v16},~{v17},~{v18},~{v19},~{v20},~{v21},~{v22},~{v23},~{v24},~{v25},~{v26},~{v27},~{v28},~{v29},~{v30},~{v31},~{nzcv},~{memory}",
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
                comptime if PERNO_FIBER_LINK_CALLER_FP:
                    var to_root_fp = _link_fp_root_addr(to_ctx)
                    comptime if PERNO_FIBER_SAVE_FP_CTRL:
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
                                "testq %rdx, %rdx\n"
                                "jz 1f\n"
                                "movq %rbp, 0(%rdx)\n"
                                "movq %rax, 8(%rdx)\n"
                                "1:\n"
                                "stmxcsr 0x40(%rdi)\n"
                                "fnstcw 0x44(%rdi)\n"
                                "movq 0x00(%rsi), %rbx\n"
                                "movq 0x08(%rsi), %rbp\n"
                                "movq 0x10(%rsi), %r12\n"
                                "movq 0x18(%rsi), %r13\n"
                                "movq 0x20(%rsi), %r14\n"
                                "movq 0x28(%rsi), %r15\n"
                                "ldmxcsr 0x40(%rsi)\n"
                                "fldcw 0x44(%rsi)\n"
                                "movq 0x30(%rsi), %rsp\n"
                                "pushq 0x38(%rsi)\n"
                                "retq\n"
                            ),
                            constraints="{rdi},{rsi},{rdx},~{rax},~{memory}",
                        ](from_ctx, to_ctx, to_root_fp)
                    else:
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
                                "testq %rdx, %rdx\n"
                                "jz 1f\n"
                                "movq %rbp, 0(%rdx)\n"
                                "movq %rax, 8(%rdx)\n"
                                "1:\n"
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
                            constraints="{rdi},{rsi},{rdx},~{rax},~{memory}",
                        ](from_ctx, to_ctx, to_root_fp)
                else:
                    comptime if PERNO_FIBER_SAVE_FP_CTRL:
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
                                "stmxcsr 0x40(%rdi)\n"
                                "fnstcw 0x44(%rdi)\n"
                                "movq 0x00(%rsi), %rbx\n"
                                "movq 0x08(%rsi), %rbp\n"
                                "movq 0x10(%rsi), %r12\n"
                                "movq 0x18(%rsi), %r13\n"
                                "movq 0x20(%rsi), %r14\n"
                                "movq 0x28(%rsi), %r15\n"
                                "ldmxcsr 0x40(%rsi)\n"
                                "fldcw 0x44(%rsi)\n"
                                "movq 0x30(%rsi), %rsp\n"
                                "pushq 0x38(%rsi)\n"
                                "retq\n"
                            ),
                            constraints="{rdi},{rsi},~{rax},~{memory}",
                        ](from_ctx, to_ctx)
                    else:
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
                comptime if PERNO_FIBER_LINK_CALLER_FP:
                    var to_root_fp = _link_fp_root_addr(to_ctx)
                    comptime if PERNO_FIBER_SAVE_FP_CTRL:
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
                                "testq %rdx, %rdx\n"
                                "jz 2f\n"
                                "movq %rbp, 0(%rdx)\n"
                                "movq %rax, 8(%rdx)\n"
                                "2:\n"
                                "stmxcsr 0x40(%rdi)\n"
                                "fnstcw 0x44(%rdi)\n"
                                "movq 0x00(%rsi), %rbx\n"
                                "movq 0x08(%rsi), %rbp\n"
                                "movq 0x10(%rsi), %r12\n"
                                "movq 0x18(%rsi), %r13\n"
                                "movq 0x20(%rsi), %r14\n"
                                "movq 0x28(%rsi), %r15\n"
                                "ldmxcsr 0x40(%rsi)\n"
                                "fldcw 0x44(%rsi)\n"
                                "movq 0x30(%rsi), %rsp\n"
                                "movq 0x38(%rsi), %rax\n"
                                "jmpq *%rax\n"
                                "1:\n"
                            ),
                            constraints="{rdi},{rsi},{rdx},~{rax},~{rcx},~{r8},~{r9},~{r10},~{r11},~{xmm0},~{xmm1},~{xmm2},~{xmm3},~{xmm4},~{xmm5},~{xmm6},~{xmm7},~{xmm8},~{xmm9},~{xmm10},~{xmm11},~{xmm12},~{xmm13},~{xmm14},~{xmm15},~{flags},~{memory}",
                        ](from_ctx, to_ctx, to_root_fp)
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
                                "testq %rdx, %rdx\n"
                                "jz 2f\n"
                                "movq %rbp, 0(%rdx)\n"
                                "movq %rax, 8(%rdx)\n"
                                "2:\n"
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
                            constraints="{rdi},{rsi},{rdx},~{rax},~{rcx},~{r8},~{r9},~{r10},~{r11},~{xmm0},~{xmm1},~{xmm2},~{xmm3},~{xmm4},~{xmm5},~{xmm6},~{xmm7},~{xmm8},~{xmm9},~{xmm10},~{xmm11},~{xmm12},~{xmm13},~{xmm14},~{xmm15},~{flags},~{memory}",
                        ](from_ctx, to_ctx, to_root_fp)
                else:
                    comptime if PERNO_FIBER_SAVE_FP_CTRL:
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
                                "stmxcsr 0x40(%rdi)\n"
                                "fnstcw 0x44(%rdi)\n"
                                "movq 0x00(%rsi), %rbx\n"
                                "movq 0x08(%rsi), %rbp\n"
                                "movq 0x10(%rsi), %r12\n"
                                "movq 0x18(%rsi), %r13\n"
                                "movq 0x20(%rsi), %r14\n"
                                "movq 0x28(%rsi), %r15\n"
                                "ldmxcsr 0x40(%rsi)\n"
                                "fldcw 0x44(%rsi)\n"
                                "movq 0x30(%rsi), %rsp\n"
                                "movq 0x38(%rsi), %rax\n"
                                "jmpq *%rax\n"
                                "1:\n"
                            ),
                            constraints="{rdi},{rsi},~{rax},~{rcx},~{rdx},~{r8},~{r9},~{r10},~{r11},~{xmm0},~{xmm1},~{xmm2},~{xmm3},~{xmm4},~{xmm5},~{xmm6},~{xmm7},~{xmm8},~{xmm9},~{xmm10},~{xmm11},~{xmm12},~{xmm13},~{xmm14},~{xmm15},~{flags},~{memory}",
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
    caller_ctx: MutPointer[FiberContext, MutUnsafeUntrackedOrigin],
    fiber_sp: UInt64,
    entry_fn: UInt64,
    arg_u64: UInt64,
):
    """Zero-RAS-drift first-entry switch: saves `caller_ctx`, swaps `sp`, zeroes
    the root frame/return sentinel for clean debugger unwinding, and jumps
    directly to `entry_fn(arg_u64)` via `br`/`jmpq` so the caller return PC
    remains matched on the hardware RAS/RSB when the fiber exits via
    `_restore_context_impl`.
    """
    comptime if CompilationTarget.is_arm():
        comptime if _USE_NAKED_SWITCH:
            comptime if PERNO_FIBER_LINK_CALLER_FP:
                comptime if PERNO_FIBER_SAVE_FP_CTRL:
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
                            "mrs x9, fpcr\n"
                            "str x9, [x0, #104]\n"
                            "stp d8, d9, [x0, #112]\n"
                            "stp d10, d11, [x0, #128]\n"
                            "stp d12, d13, [x0, #144]\n"
                            "stp d14, d15, [x0, #160]\n"
                            "stp x29, x30, [x1, #-16]!\n"
                            "mov sp, x1\n"
                            "mov x29, x1\n"
                            "adr x30, 2f\n"
                            "mov x0, x3\n"
                            "br x2\n"
                            "2:\n"
                            "brk #0x1\n"
                        ),
                        constraints="{x0},{x1},{x2},{x3},~{x9},~{memory}",
                    ](caller_ctx, fiber_sp, entry_fn, arg_u64)
                else:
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
                            "stp x29, x30, [x1, #-16]!\n"
                            "mov sp, x1\n"
                            "mov x29, x1\n"
                            "adr x30, 2f\n"
                            "mov x0, x3\n"
                            "br x2\n"
                            "2:\n"
                            "brk #0x1\n"
                        ),
                        constraints="{x0},{x1},{x2},{x3},~{x9},~{memory}",
                    ](caller_ctx, fiber_sp, entry_fn, arg_u64)
            else:
                comptime if PERNO_FIBER_SAVE_FP_CTRL:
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
                            "mrs x9, fpcr\n"
                            "str x9, [x0, #104]\n"
                            "stp d8, d9, [x0, #112]\n"
                            "stp d10, d11, [x0, #128]\n"
                            "stp d12, d13, [x0, #144]\n"
                            "stp d14, d15, [x0, #160]\n"
                            "stp xzr, xzr, [x1, #-16]!\n"
                            "mov sp, x1\n"
                            "mov x29, #0\n"
                            "mov x30, #0\n"
                            "mov x0, x3\n"
                            "br x2\n"
                        ),
                        constraints="{x0},{x1},{x2},{x3},~{x9},~{memory}",
                    ](caller_ctx, fiber_sp, entry_fn, arg_u64)
                else:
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
                            "stp xzr, xzr, [x1, #-16]!\n"
                            "mov sp, x1\n"
                            "mov x29, #0\n"
                            "mov x30, #0\n"
                            "mov x0, x3\n"
                            "br x2\n"
                        ),
                        constraints="{x0},{x1},{x2},{x3},~{x9},~{memory}",
                    ](caller_ctx, fiber_sp, entry_fn, arg_u64)
        else:
            comptime if PERNO_FIBER_LINK_CALLER_FP:
                comptime if PERNO_FIBER_SAVE_FP_CTRL:
                    _inline_asm_aligned[
                        (
                            "stp x19, x20, [x0, #0]\n"
                            "stp x21, x22, [x0, #16]\n"
                            "stp x23, x24, [x0, #32]\n"
                            "stp x25, x26, [x0, #48]\n"
                            "stp x27, x28, [x0, #64]\n"
                            "adr x9, 1f\n"
                            "stp x29, x9, [x0, #80]\n"
                            "stp x29, x9, [x1, #-16]!\n"
                            "mov x9, sp\n"
                            "str x9, [x0, #96]\n"
                            "mrs x9, fpcr\n"
                            "str x9, [x0, #104]\n"
                            "stp d8, d9, [x0, #112]\n"
                            "stp d10, d11, [x0, #128]\n"
                            "stp d12, d13, [x0, #144]\n"
                            "stp d14, d15, [x0, #160]\n"
                            "mov sp, x1\n"
                            "mov x29, x1\n"
                            "adr x30, 2f\n"
                            "mov x0, x3\n"
                            "br x2\n"
                            "2:\n"
                            "brk #0x1\n"
                            "1:\n"
                        ),
                        constraints="{x0},{x1},{x2},{x3},~{x4},~{x5},~{x6},~{x7},~{x8},~{x9},~{x10},~{x11},~{x12},~{x13},~{x14},~{x15},~{x16},~{x17},~{x30},~{v0},~{v1},~{v2},~{v3},~{v4},~{v5},~{v6},~{v7},~{v16},~{v17},~{v18},~{v19},~{v20},~{v21},~{v22},~{v23},~{v24},~{v25},~{v26},~{v27},~{v28},~{v29},~{v30},~{v31},~{nzcv},~{memory}",
                    ](caller_ctx, fiber_sp, entry_fn, arg_u64)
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
                            "stp x29, x9, [x1, #-16]!\n"
                            "mov x9, sp\n"
                            "str x9, [x0, #96]\n"
                            "stp d8, d9, [x0, #112]\n"
                            "stp d10, d11, [x0, #128]\n"
                            "stp d12, d13, [x0, #144]\n"
                            "stp d14, d15, [x0, #160]\n"
                            "mov sp, x1\n"
                            "mov x29, x1\n"
                            "adr x30, 2f\n"
                            "mov x0, x3\n"
                            "br x2\n"
                            "2:\n"
                            "brk #0x1\n"
                            "1:\n"
                        ),
                        constraints="{x0},{x1},{x2},{x3},~{x4},~{x5},~{x6},~{x7},~{x8},~{x9},~{x10},~{x11},~{x12},~{x13},~{x14},~{x15},~{x16},~{x17},~{x30},~{v0},~{v1},~{v2},~{v3},~{v4},~{v5},~{v6},~{v7},~{v16},~{v17},~{v18},~{v19},~{v20},~{v21},~{v22},~{v23},~{v24},~{v25},~{v26},~{v27},~{v28},~{v29},~{v30},~{v31},~{nzcv},~{memory}",
                    ](caller_ctx, fiber_sp, entry_fn, arg_u64)
            else:
                comptime if PERNO_FIBER_SAVE_FP_CTRL:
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
                            "mrs x9, fpcr\n"
                            "str x9, [x0, #104]\n"
                            "stp d8, d9, [x0, #112]\n"
                            "stp d10, d11, [x0, #128]\n"
                            "stp d12, d13, [x0, #144]\n"
                            "stp d14, d15, [x0, #160]\n"
                            "stp xzr, xzr, [x1, #-16]!\n"
                            "mov sp, x1\n"
                            "mov x29, #0\n"
                            "mov x30, #0\n"
                            "mov x0, x3\n"
                            "br x2\n"
                            "1:\n"
                        ),
                        constraints="{x0},{x1},{x2},{x3},~{x4},~{x5},~{x6},~{x7},~{x8},~{x9},~{x10},~{x11},~{x12},~{x13},~{x14},~{x15},~{x16},~{x17},~{x30},~{v0},~{v1},~{v2},~{v3},~{v4},~{v5},~{v6},~{v7},~{v16},~{v17},~{v18},~{v19},~{v20},~{v21},~{v22},~{v23},~{v24},~{v25},~{v26},~{v27},~{v28},~{v29},~{v30},~{v31},~{nzcv},~{memory}",
                    ](caller_ctx, fiber_sp, entry_fn, arg_u64)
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
                            "stp xzr, xzr, [x1, #-16]!\n"
                            "mov sp, x1\n"
                            "mov x29, #0\n"
                            "mov x30, #0\n"
                            "mov x0, x3\n"
                            "br x2\n"
                            "1:\n"
                        ),
                        constraints="{x0},{x1},{x2},{x3},~{x4},~{x5},~{x6},~{x7},~{x8},~{x9},~{x10},~{x11},~{x12},~{x13},~{x14},~{x15},~{x16},~{x17},~{x30},~{v0},~{v1},~{v2},~{v3},~{v4},~{v5},~{v6},~{v7},~{v16},~{v17},~{v18},~{v19},~{v20},~{v21},~{v22},~{v23},~{v24},~{v25},~{v26},~{v27},~{v28},~{v29},~{v30},~{v31},~{nzcv},~{memory}",
                    ](caller_ctx, fiber_sp, entry_fn, arg_u64)
    elif CompilationTarget.is_x86():
        comptime if _USE_NAKED_SWITCH:
            comptime if PERNO_FIBER_LINK_CALLER_FP:
                comptime if PERNO_FIBER_SAVE_FP_CTRL:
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
                            "stmxcsr 0x40(%rdi)\n"
                            "fnstcw 0x44(%rdi)\n"
                            "movq %rbp, -16(%rsi)\n"
                            "movq %rax, -8(%rsi)\n"
                            "leaq -16(%rsi), %rbp\n"
                            "leaq 2f(%rip), %rax\n"
                            "movq %rax, -24(%rsi)\n"
                            "leaq -24(%rsi), %rsp\n"
                            "movq %rcx, %rdi\n"
                            "jmpq *%rdx\n"
                            "2:\n"
                            "ud2\n"
                        ),
                        constraints="{rdi},{rsi},{rdx},{rcx},~{rax},~{memory}",
                    ](caller_ctx, fiber_sp, entry_fn, arg_u64)
                else:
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
                            "movq %rbp, -16(%rsi)\n"
                            "movq %rax, -8(%rsi)\n"
                            "leaq -16(%rsi), %rbp\n"
                            "leaq 2f(%rip), %rax\n"
                            "movq %rax, -24(%rsi)\n"
                            "leaq -24(%rsi), %rsp\n"
                            "movq %rcx, %rdi\n"
                            "jmpq *%rdx\n"
                            "2:\n"
                            "ud2\n"
                        ),
                        constraints="{rdi},{rsi},{rdx},{rcx},~{rax},~{memory}",
                    ](caller_ctx, fiber_sp, entry_fn, arg_u64)
            else:
                comptime if PERNO_FIBER_SAVE_FP_CTRL:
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
                            "stmxcsr 0x40(%rdi)\n"
                            "fnstcw 0x44(%rdi)\n"
                            "movq $$0, -8(%rsi)\n"
                            "leaq -8(%rsi), %rsp\n"
                            "xorl %ebp, %ebp\n"
                            "movq %rcx, %rdi\n"
                            "jmpq *%rdx\n"
                        ),
                        constraints="{rdi},{rsi},{rdx},{rcx},~{rax},~{memory}",
                    ](caller_ctx, fiber_sp, entry_fn, arg_u64)
                else:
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
                            "movq $$0, -8(%rsi)\n"
                            "leaq -8(%rsi), %rsp\n"
                            "xorl %ebp, %ebp\n"
                            "movq %rcx, %rdi\n"
                            "jmpq *%rdx\n"
                        ),
                        constraints="{rdi},{rsi},{rdx},{rcx},~{rax},~{memory}",
                    ](caller_ctx, fiber_sp, entry_fn, arg_u64)
        else:
            comptime if PERNO_FIBER_LINK_CALLER_FP:
                comptime if PERNO_FIBER_SAVE_FP_CTRL:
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
                            "stmxcsr 0x40(%rdi)\n"
                            "fnstcw 0x44(%rdi)\n"
                            "movq %rbp, -16(%rsi)\n"
                            "movq %rax, -8(%rsi)\n"
                            "leaq -16(%rsi), %rbp\n"
                            "leaq 2f(%rip), %rax\n"
                            "movq %rax, -24(%rsi)\n"
                            "leaq -24(%rsi), %rsp\n"
                            "movq %rcx, %rdi\n"
                            "jmpq *%rdx\n"
                            "2:\n"
                            "ud2\n"
                            "1:\n"
                        ),
                        constraints="{rdi},{rsi},{rdx},{rcx},~{rax},~{r8},~{r9},~{r10},~{r11},~{xmm0},~{xmm1},~{xmm2},~{xmm3},~{xmm4},~{xmm5},~{xmm6},~{xmm7},~{xmm8},~{xmm9},~{xmm10},~{xmm11},~{xmm12},~{xmm13},~{xmm14},~{xmm15},~{flags},~{memory}",
                    ](caller_ctx, fiber_sp, entry_fn, arg_u64)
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
                            "movq %rbp, -16(%rsi)\n"
                            "movq %rax, -8(%rsi)\n"
                            "leaq -16(%rsi), %rbp\n"
                            "leaq 2f(%rip), %rax\n"
                            "movq %rax, -24(%rsi)\n"
                            "leaq -24(%rsi), %rsp\n"
                            "movq %rcx, %rdi\n"
                            "jmpq *%rdx\n"
                            "2:\n"
                            "ud2\n"
                            "1:\n"
                        ),
                        constraints="{rdi},{rsi},{rdx},{rcx},~{rax},~{r8},~{r9},~{r10},~{r11},~{xmm0},~{xmm1},~{xmm2},~{xmm3},~{xmm4},~{xmm5},~{xmm6},~{xmm7},~{xmm8},~{xmm9},~{xmm10},~{xmm11},~{xmm12},~{xmm13},~{xmm14},~{xmm15},~{flags},~{memory}",
                    ](caller_ctx, fiber_sp, entry_fn, arg_u64)
            else:
                comptime if PERNO_FIBER_SAVE_FP_CTRL:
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
                            "stmxcsr 0x40(%rdi)\n"
                            "fnstcw 0x44(%rdi)\n"
                            "movq $$0, -8(%rsi)\n"
                            "leaq -8(%rsi), %rsp\n"
                            "xorl %ebp, %ebp\n"
                            "movq %rcx, %rdi\n"
                            "jmpq *%rdx\n"
                            "1:\n"
                        ),
                        constraints="{rdi},{rsi},{rdx},{rcx},~{rax},~{r8},~{r9},~{r10},~{r11},~{xmm0},~{xmm1},~{xmm2},~{xmm3},~{xmm4},~{xmm5},~{xmm6},~{xmm7},~{xmm8},~{xmm9},~{xmm10},~{xmm11},~{xmm12},~{xmm13},~{xmm14},~{xmm15},~{flags},~{memory}",
                    ](caller_ctx, fiber_sp, entry_fn, arg_u64)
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
                            "movq $$0, -8(%rsi)\n"
                            "leaq -8(%rsi), %rsp\n"
                            "xorl %ebp, %ebp\n"
                            "movq %rcx, %rdi\n"
                            "jmpq *%rdx\n"
                            "1:\n"
                        ),
                        constraints="{rdi},{rsi},{rdx},{rcx},~{rax},~{r8},~{r9},~{r10},~{r11},~{xmm0},~{xmm1},~{xmm2},~{xmm3},~{xmm4},~{xmm5},~{xmm6},~{xmm7},~{xmm8},~{xmm9},~{xmm10},~{xmm11},~{xmm12},~{xmm13},~{xmm14},~{xmm15},~{flags},~{memory}",
                    ](caller_ctx, fiber_sp, entry_fn, arg_u64)


@inline(.never)
def _restore_context_impl(
    to_ctx: MutPointer[FiberContext, MutUnsafeUntrackedOrigin],
):
    """One-way context restore on fiber exit: skips dead-fiber register saves
    and returns via RAS/RSB-predicted `ret`/`retq`.
    """
    comptime if CompilationTarget.is_arm():
        comptime if _USE_NAKED_SWITCH:
            comptime if PERNO_FIBER_SAVE_FP_CTRL:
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
                        "ldr x9, [x0, #104]\n"
                        "msr fpcr, x9\n"
                        "ldp d8, d9, [x0, #112]\n"
                        "ldp d10, d11, [x0, #128]\n"
                        "ldp d12, d13, [x0, #144]\n"
                        "ldp d14, d15, [x0, #160]\n"
                        "ret\n"
                    ),
                    constraints="{x0},~{x9},~{memory}",
                ](to_ctx)
            else:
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
        else:
            comptime if PERNO_FIBER_SAVE_FP_CTRL:
                _inline_asm_aligned[
                    (
                        "ldp x19, x20, [x0, #0]\n"
                        "ldp x21, x22, [x0, #16]\n"
                        "ldp x23, x24, [x0, #32]\n"
                        "ldp x25, x26, [x0, #48]\n"
                        "ldp x27, x28, [x0, #64]\n"
                        "ldp x29, x9, [x0, #80]\n"
                        "ldr x10, [x0, #96]\n"
                        "mov sp, x10\n"
                        "ldr x10, [x0, #104]\n"
                        "msr fpcr, x10\n"
                        "ldp d8, d9, [x0, #112]\n"
                        "ldp d10, d11, [x0, #128]\n"
                        "ldp d12, d13, [x0, #144]\n"
                        "ldp d14, d15, [x0, #160]\n"
                        "br x9\n"
                    ),
                    constraints="{x0},~{x9},~{x10},~{memory}",
                ](to_ctx)
            else:
                _inline_asm_aligned[
                    (
                        "ldp x19, x20, [x0, #0]\n"
                        "ldp x21, x22, [x0, #16]\n"
                        "ldp x23, x24, [x0, #32]\n"
                        "ldp x25, x26, [x0, #48]\n"
                        "ldp x27, x28, [x0, #64]\n"
                        "ldp x29, x9, [x0, #80]\n"
                        "ldr x10, [x0, #96]\n"
                        "mov sp, x10\n"
                        "ldp d8, d9, [x0, #112]\n"
                        "ldp d10, d11, [x0, #128]\n"
                        "ldp d12, d13, [x0, #144]\n"
                        "ldp d14, d15, [x0, #160]\n"
                        "br x9\n"
                    ),
                    constraints="{x0},~{x9},~{x10},~{memory}",
                ](to_ctx)
    elif CompilationTarget.is_x86():
        comptime if _USE_NAKED_SWITCH:
            comptime if PERNO_FIBER_SAVE_FP_CTRL:
                _inline_asm_naked[
                    (
                        "movq 0x00(%rdi), %rbx\n"
                        "movq 0x08(%rdi), %rbp\n"
                        "movq 0x10(%rdi), %r12\n"
                        "movq 0x18(%rdi), %r13\n"
                        "movq 0x20(%rdi), %r14\n"
                        "movq 0x28(%rdi), %r15\n"
                        "ldmxcsr 0x40(%rdi)\n"
                        "fldcw 0x44(%rdi)\n"
                        "movq 0x30(%rdi), %rsp\n"
                        "pushq 0x38(%rdi)\n"
                        "retq\n"
                    ),
                    constraints="{rdi},~{memory}",
                ](to_ctx)
            else:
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
        else:
            comptime if PERNO_FIBER_SAVE_FP_CTRL:
                _inline_asm_aligned[
                    (
                        "movq 0x00(%rdi), %rbx\n"
                        "movq 0x08(%rdi), %rbp\n"
                        "movq 0x10(%rdi), %r12\n"
                        "movq 0x18(%rdi), %r13\n"
                        "movq 0x20(%rdi), %r14\n"
                        "movq 0x28(%rdi), %r15\n"
                        "ldmxcsr 0x40(%rdi)\n"
                        "fldcw 0x44(%rdi)\n"
                        "movq 0x30(%rdi), %rsp\n"
                        "movq 0x38(%rdi), %rax\n"
                        "jmpq *%rax\n"
                    ),
                    constraints="{rdi},~{rax},~{memory}",
                ](to_ctx)
            else:
                _inline_asm_aligned[
                    (
                        "movq 0x00(%rdi), %rbx\n"
                        "movq 0x08(%rdi), %rbp\n"
                        "movq 0x10(%rdi), %r12\n"
                        "movq 0x18(%rdi), %r13\n"
                        "movq 0x20(%rdi), %r14\n"
                        "movq 0x28(%rdi), %r15\n"
                        "movq 0x30(%rdi), %rsp\n"
                        "movq 0x38(%rdi), %rax\n"
                        "jmpq *%rax\n"
                    ),
                    constraints="{rdi},~{rax},~{memory}",
                ](to_ctx)


@inline(.always)
def enter_new_fiber(
    caller_ctx: MutPointer[FiberContext, MutUnsafeUntrackedOrigin],
    fiber_sp: UInt64,
    entry_fn: FiberEntryFn,
    arg_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin],
):
    """Enters a brand-new fiber directly on `fiber_sp` (zero `init_context` stores, zero RAS push).
    """
    var fn_val = entry_fn
    var fn_u64 = Pointer(to=fn_val).unsafe_bitcast[UInt64]()[]
    _enter_new_fiber_impl(caller_ctx, fiber_sp, fn_u64, UInt64(Int(arg_ptr)))


@inline(.always)
def restore_context(
    to_ctx: MutPointer[FiberContext, MutUnsafeUntrackedOrigin],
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
    var f_raw = from_ctx.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var t_raw = to_ctx.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    comptime if sanitize_address:
        _asan_start_for_switch(f_raw, t_raw, exiting=False)
        _switch_context_impl(f_raw, t_raw)
        _asan_finish_for_ctx(f_raw)
    else:
        _switch_context_impl(f_raw, t_raw)


@inline(.always)
def exit_fiber_context(
    from_ctx: MutPointer[FiberContext, MutUnsafeUntrackedOrigin],
    to_ctx: MutPointer[FiberContext, MutUnsafeUntrackedOrigin],
):
    """Final one-way switch out of a completed fiber back to `to_ctx`.

    Uses zero-save `restore_context` on the default `-O1`+ path, and passes
    `NULL` to `__sanitizer_start_switch_fiber` under `sanitize_address` so ASan
    destroys the exiting fiber's fake stack cleanly.
    """
    comptime if (
        USE_DIRECT_FIBER_ENTRY
        or (
            not PERNO_FIBER_USE_ASM_ORACLE
            and _USE_NAKED_SWITCH
            and not sanitize_address
        )
    ):
        restore_context(to_ctx)
    elif sanitize_address:
        _asan_start_for_switch(from_ctx, to_ctx, exiting=True)
        _switch_context_impl(from_ctx, to_ctx)
    else:
        _switch_context_impl(from_ctx, to_ctx)


@inline(.always)
def switch_context(mut from_ctx: FiberContext, mut to_ctx: FiberContext):
    """Switches execution from `from_ctx` to `to_ctx` via tracked `mut` refs."""
    switch_context(Pointer(to=from_ctx), Pointer(to=to_ctx))


def verify_fiber_context_abi():
    """Compile-time assertions verifying `FiberContext` ABI layouts."""
    comptime asan_extra = size_of[_AsanMetaSlot]()
    comptime link_fp_extra = size_of[_LinkFpMetaSlot]()
    comptime expected_x86_size = (
        (72 if PERNO_FIBER_SAVE_FP_CTRL else 64) + asan_extra + link_fp_extra
    )
    comptime expected_arm_size = 176 + asan_extra + link_fp_extra
    comptime assert size_of[FiberContextX86_64]() == expected_x86_size
    comptime assert align_of[FiberContextX86_64]() == 8
    comptime assert size_of[FiberContextArm64]() == expected_arm_size
    comptime assert align_of[FiberContextArm64]() == 8
    comptime if CompilationTarget.is_x86():
        comptime assert size_of[FiberContext]() == expected_x86_size
        comptime assert align_of[FiberContext]() == 8
    else:
        comptime assert size_of[FiberContext]() == expected_arm_size
        comptime assert align_of[FiberContext]() == 8
