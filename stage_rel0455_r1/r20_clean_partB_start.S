/*
 * Phase R8 Part B EL1 startup: QEMU virt, MMU on, stack in the RWX
 * 0x45000000 2 MiB block, then enter the C harness.
 *
 * Hardening for the EL1 harness: VBAR_EL1 points at a 2 KiB vector table at
 * 0x45030000.  Any unexpected exception records the vector index, ESR_EL1,
 * FAR_EL1, ELR_EL1, SPSR_EL1 and a magic word at 0xA1021D700 and branches
 * to test_done instead of vectoring to unmapped PC 0x200 forever (which used
 * to grow qemu-debug.log without bound).  The runner asserts the magic word
 * is absent before it trusts the result.
 */
#define EXC_SAVE 0xA1021D700

        .text
        .balign 0x800
        .global z8p_vectors
z8p_vectors:
        .balign 0x80
        mov     x0, #0
        b       exc_common
        .balign 0x80
        mov     x0, #1
        b       exc_common
        .balign 0x80
        mov     x0, #2
        b       exc_common
        .balign 0x80
        mov     x0, #3
        b       exc_common
        .balign 0x80
        mov     x0, #4
        b       exc_common
        .balign 0x80
        mov     x0, #5
        b       exc_common
        .balign 0x80
        mov     x0, #6
        b       exc_common
        .balign 0x80
        mov     x0, #7
        b       exc_common
        .balign 0x80
        mov     x0, #8
        b       exc_common
        .balign 0x80
        mov     x0, #9
        b       exc_common
        .balign 0x80
        mov     x0, #10
        b       exc_common
        .balign 0x80
        mov     x0, #11
        b       exc_common
        .balign 0x80
        mov     x0, #12
        b       exc_common
        .balign 0x80
        mov     x0, #13
        b       exc_common
        .balign 0x80
        mov     x0, #14
        b       exc_common
        .balign 0x80
        mov     x0, #15
        b       exc_common

exc_common:
        ldr     x1, =EXC_SAVE
        str     x0, [x1, #0]            /* vector index                  */
        mrs     x2, esr_el1
        str     x2, [x1, #8]
        mrs     x2, far_el1
        str     x2, [x1, #16]
        mrs     x2, elr_el1
        str     x2, [x1, #24]
        mrs     x2, spsr_el1
        str     x2, [x1, #32]
        mov     x2, #0xBAD0
        movk    x2, #0xBAD0, lsl #16
        str     x2, [x1, #40]           /* fault magic                   */
        b       test_done
        .ltorg

        .balign 4
        .global _start
        .type _start,%function
_start:
        ldr     x0, =z8p_vectors
        msr     vbar_el1, x0
        isb
        ldr     x0, =0x45010000
        msr     ttbr0_el1, x0
        ldr     x0, =0x200003510
        msr     tcr_el1, x0
        ldr     x0, =0x44FFBB0400
        msr     mair_el1, x0
        ldr     x0, =0x300000
        msr     cpacr_el1, x0
        dsb     sy
        isb
        ldr     x0, =0x30D00801        /* MMU on, SCTLR_EL1.A = 0 */
        msr     sctlr_el1, x0
        isb
        ldr     x16, =0x45028000
        mov     sp, x16
        bl      c_main
        b       test_done
1:      b       1b
        .size _start, .-_start

        .balign 16
        .global test_done
test_done:
        b       test_done
