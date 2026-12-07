/* Perno Fiber Context Switch Oracle — x86_64 SysV ABI (ELF)
 *
 * FiberContext layout (64 bytes, align 8):
 *   0x00: rbx
 *   0x08: rbp
 *   0x10: r12
 *   0x18: r13
 *   0x20: r14
 *   0x28: r15
 *   0x30: rsp
 *   0x38: rip
 *
 * Initial stack setup for perno_fiber_trampoline:
 *   r12 = entry_fn (def(MutOpaquePointer) thin -> None)
 *   r13 = arg_ptr  (MutOpaquePointer)
 *   rbp = 0
 *   rsp = stack_top - 8  (rsp % 16 == 8 at trampoline entry)
 *   rip = perno_fiber_trampoline
 */

.text
.p2align 4
.globl perno_fiber_switch
.type perno_fiber_switch, @function
perno_fiber_switch:
    .cfi_startproc
    .cfi_def_cfa %rsp, 8
    .cfi_offset %rip, -8
    movq %rbx, 0x00(%rdi)
    movq %rbp, 0x08(%rdi)
    movq %r12, 0x10(%rdi)
    movq %r13, 0x18(%rdi)
    movq %r14, 0x20(%rdi)
    movq %r15, 0x28(%rdi)
    leaq 8(%rsp), %rax
    movq %rax, 0x30(%rdi)
    movq (%rsp), %rax
    movq %rax, 0x38(%rdi)

    /* Saved caller registers live in (%rdi) while loading target context */
    .cfi_def_cfa %rdi, 0
    .cfi_offset %rbx, 0x00
    .cfi_offset %rbp, 0x08
    .cfi_offset %r12, 0x10
    .cfi_offset %r13, 0x18
    .cfi_offset %r14, 0x20
    .cfi_offset %r15, 0x28
    .cfi_offset %rip, 0x38

    movq 0x00(%rsi), %rbx
    movq 0x08(%rsi), %rbp
    movq 0x10(%rsi), %r12
    movq 0x18(%rsi), %r13
    movq 0x20(%rsi), %r14
    movq 0x28(%rsi), %r15
    movq 0x30(%rsi), %rsp
    .cfi_def_cfa %rsp, 0
    .cfi_restore %rbx
    .cfi_restore %rbp
    .cfi_restore %r12
    .cfi_restore %r13
    .cfi_restore %r14
    .cfi_restore %r15
    /* RSB-predicted return instead of mispredicting indirect jmpq *%rax */
    pushq 0x38(%rsi)
    .cfi_def_cfa_offset 8
    .cfi_offset %rip, -8
    retq
    .cfi_endproc
.size perno_fiber_switch, .-perno_fiber_switch

.p2align 4
.globl perno_fiber_trampoline
.type perno_fiber_trampoline, @function
perno_fiber_trampoline:
    .cfi_startproc
    .cfi_def_cfa %rsp, 8
    .cfi_undefined %rip
    /* Entry invariant: rsp % 16 == 8 and (%rsp) == 0; pushq %rbp aligns rsp % 16 == 0 before call */
    pushq %rbp
    .cfi_def_cfa_offset 16
    .cfi_offset %rbp, -16
    movq %rsp, %rbp
    .cfi_def_cfa_register %rbp
    movq %r13, %rdi
    callq *%r12
    ud2
    .cfi_endproc
.size perno_fiber_trampoline, .-perno_fiber_trampoline

/* Caller-FP linked variant (`-D PERNO_FIBER_LINK_CALLER_FP=1`):
 *   %rdi = from_ctx, %rsi = to_ctx, %rdx = to_root_fp_addr (0 for OS thread)
 */
.p2align 4
.globl perno_fiber_switch_link_fp
.type perno_fiber_switch_link_fp, @function
perno_fiber_switch_link_fp:
    .cfi_startproc
    .cfi_def_cfa %rsp, 8
    .cfi_offset %rip, -8
    movq %rbx, 0x00(%rdi)
    movq %rbp, 0x08(%rdi)
    movq %r12, 0x10(%rdi)
    movq %r13, 0x18(%rdi)
    movq %r14, 0x20(%rdi)
    movq %r15, 0x28(%rdi)
    leaq 8(%rsp), %rax
    movq %rax, 0x30(%rdi)
    movq (%rsp), %rax
    movq %rax, 0x38(%rdi)

    testq %rdx, %rdx
    jz 1f
    movq %rbp, 0(%rdx)
    movq %rax, 8(%rdx)
1:
    .cfi_def_cfa %rdi, 0
    .cfi_offset %rbx, 0x00
    .cfi_offset %rbp, 0x08
    .cfi_offset %r12, 0x10
    .cfi_offset %r13, 0x18
    .cfi_offset %r14, 0x20
    .cfi_offset %r15, 0x28
    .cfi_offset %rip, 0x38

    movq 0x00(%rsi), %rbx
    movq 0x08(%rsi), %rbp
    movq 0x10(%rsi), %r12
    movq 0x18(%rsi), %r13
    movq 0x20(%rsi), %r14
    movq 0x28(%rsi), %r15
    movq 0x30(%rsi), %rsp
    .cfi_def_cfa %rsp, 0
    .cfi_restore %rbx
    .cfi_restore %rbp
    .cfi_restore %r12
    .cfi_restore %r13
    .cfi_restore %r14
    .cfi_restore %r15
    pushq 0x38(%rsi)
    .cfi_def_cfa_offset 8
    .cfi_offset %rip, -8
    retq
    .cfi_endproc
.size perno_fiber_switch_link_fp, .-perno_fiber_switch_link_fp

.p2align 4
.globl perno_fiber_trampoline_link_fp
.type perno_fiber_trampoline_link_fp, @function
perno_fiber_trampoline_link_fp:
    .cfi_startproc
    .cfi_def_cfa %rbp, 16
    .cfi_offset %rbp, -16
    .cfi_offset %rip, -8
    /* Entry invariant: rsp = stack_top - 24 (rsp % 16 == 8), rbp = stack_top - 16 (root_fp) */
    leaq 1f(%rip), %rax
    movq %rax, (%rsp)
    pushq %rbp
    .cfi_def_cfa %rsp, 32
    movq %rsp, %rbp
    .cfi_def_cfa_register %rbp
    movq %r13, %rdi
    callq *%r12
1:
    ud2
    .cfi_endproc
.size perno_fiber_trampoline_link_fp, .-perno_fiber_trampoline_link_fp

.section .note.GNU-stack,"",@progbits
