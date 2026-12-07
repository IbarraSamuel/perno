/* Perno Fiber Context Switch Oracle — AArch64 Linux ABI (ELF)
 *
 * FiberContext layout (176 bytes, align 8; 21 callee-saved 8B regs + 8B pad):
 *   0x00..0x48: x19..x28
 *   0x50:       x29 (fp)
 *   0x58:       x30 (lr)
 *   0x60:       sp
 *   0x68:       _pad
 *   0x70..0xa8: d8..d15
 *
 * Initial stack setup for perno_fiber_trampoline:
 *   x19 = entry_fn
 *   x20 = arg_ptr
 *   x29 = 0
 *   x30 = perno_fiber_trampoline
 *   sp  = stack_top (sp % 16 == 0)
 */

.text
.p2align 2
.globl perno_fiber_switch
.type perno_fiber_switch, @function
perno_fiber_switch:
    .cfi_startproc
    .cfi_def_cfa sp, 0
    stp x19, x20, [x0, #0x00]
    stp x21, x22, [x0, #0x10]
    stp x23, x24, [x0, #0x20]
    stp x25, x26, [x0, #0x30]
    stp x27, x28, [x0, #0x40]
    stp x29, x30, [x0, #0x50]
    mov x9, sp
    str x9, [x0, #0x60]
    stp d8, d9, [x0, #0x70]
    stp d10, d11, [x0, #0x80]
    stp d12, d13, [x0, #0x90]
    stp d14, d15, [x0, #0xa0]

    /* Saved caller registers reside in [x0, #0x00..#0x58] while switching */
    .cfi_def_cfa x0, 0
    .cfi_offset x19, 0x00
    .cfi_offset x20, 0x08
    .cfi_offset x21, 0x10
    .cfi_offset x22, 0x18
    .cfi_offset x23, 0x20
    .cfi_offset x24, 0x28
    .cfi_offset x25, 0x30
    .cfi_offset x26, 0x38
    .cfi_offset x27, 0x40
    .cfi_offset x28, 0x48
    .cfi_offset x29, 0x50
    .cfi_offset x30, 0x58

    ldp x19, x20, [x1, #0x00]
    ldp x21, x22, [x1, #0x10]
    ldp x23, x24, [x1, #0x20]
    ldp x25, x26, [x1, #0x30]
    ldp x27, x28, [x1, #0x40]
    ldp x29, x30, [x1, #0x50]
    ldr x9, [x1, #0x60]
    mov sp, x9
    .cfi_def_cfa sp, 0
    .cfi_restore x19
    .cfi_restore x20
    .cfi_restore x21
    .cfi_restore x22
    .cfi_restore x23
    .cfi_restore x24
    .cfi_restore x25
    .cfi_restore x26
    .cfi_restore x27
    .cfi_restore x28
    .cfi_restore x29
    .cfi_restore x30
    ldp d8, d9, [x1, #0x70]
    ldp d10, d11, [x1, #0x80]
    ldp d12, d13, [x1, #0x90]
    ldp d14, d15, [x1, #0xa0]
    ret
    .cfi_endproc
.size perno_fiber_switch, .-perno_fiber_switch

.p2align 2
.globl perno_fiber_trampoline
.type perno_fiber_trampoline, @function
perno_fiber_trampoline:
    .cfi_startproc
    .cfi_def_cfa sp, 0
    .cfi_undefined x30
    stp xzr, xzr, [sp, #-16]!
    .cfi_def_cfa_offset 16
    .cfi_offset x29, -16
    .cfi_offset x30, -8
    mov x29, sp
    .cfi_def_cfa x29, 16
    mov x0, x20
    blr x19
    brk #0x1
    .cfi_endproc
.size perno_fiber_trampoline, .-perno_fiber_trampoline

/* Caller-FP linked variant (`-D PERNO_FIBER_LINK_CALLER_FP=1`):
 *   x0 = from_ctx, x1 = to_ctx, x2 = to_root_fp_addr (0 for OS thread)
 */
.p2align 2
.globl perno_fiber_switch_link_fp
.type perno_fiber_switch_link_fp, @function
perno_fiber_switch_link_fp:
    .cfi_startproc
    .cfi_def_cfa sp, 0
    stp x19, x20, [x0, #0x00]
    stp x21, x22, [x0, #0x10]
    stp x23, x24, [x0, #0x20]
    stp x25, x26, [x0, #0x30]
    stp x27, x28, [x0, #0x40]
    stp x29, x30, [x0, #0x50]
    mov x9, sp
    str x9, [x0, #0x60]
    stp d8, d9, [x0, #0x70]
    stp d10, d11, [x0, #0x80]
    stp d12, d13, [x0, #0x90]
    stp d14, d15, [x0, #0xa0]

    cbz x2, 1f
    stp x29, x30, [x2]
1:
    .cfi_def_cfa x0, 0
    .cfi_offset x19, 0x00
    .cfi_offset x20, 0x08
    .cfi_offset x21, 0x10
    .cfi_offset x22, 0x18
    .cfi_offset x23, 0x20
    .cfi_offset x24, 0x28
    .cfi_offset x25, 0x30
    .cfi_offset x26, 0x38
    .cfi_offset x27, 0x40
    .cfi_offset x28, 0x48
    .cfi_offset x29, 0x50
    .cfi_offset x30, 0x58

    ldp x19, x20, [x1, #0x00]
    ldp x21, x22, [x1, #0x10]
    ldp x23, x24, [x1, #0x20]
    ldp x25, x26, [x1, #0x30]
    ldp x27, x28, [x1, #0x40]
    ldp x29, x30, [x1, #0x50]
    ldr x9, [x1, #0x60]
    mov sp, x9
    .cfi_def_cfa sp, 0
    .cfi_restore x19
    .cfi_restore x20
    .cfi_restore x21
    .cfi_restore x22
    .cfi_restore x23
    .cfi_restore x24
    .cfi_restore x25
    .cfi_restore x26
    .cfi_restore x27
    .cfi_restore x28
    .cfi_restore x29
    .cfi_restore x30
    ldp d8, d9, [x1, #0x70]
    ldp d10, d11, [x1, #0x80]
    ldp d12, d13, [x1, #0x90]
    ldp d14, d15, [x1, #0xa0]
    ret
    .cfi_endproc
.size perno_fiber_switch_link_fp, .-perno_fiber_switch_link_fp

.p2align 2
.globl perno_fiber_trampoline_link_fp
.type perno_fiber_trampoline_link_fp, @function
perno_fiber_trampoline_link_fp:
    .cfi_startproc
    .cfi_def_cfa x29, 16
    .cfi_offset x29, -16
    .cfi_offset x30, -8
    mov x0, x20
    blr x19
    brk #0x1
    .cfi_endproc
.size perno_fiber_trampoline_link_fp, .-perno_fiber_trampoline_link_fp

.section .note.GNU-stack,"",@progbits
