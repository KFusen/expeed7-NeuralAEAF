/*
 * Stage 6B-2 Part B EL1 startup: QEMU virt, MMU on, stack in the RWX
 * 0x45000000 2 MiB block, then enter the C harness.
 */
        .text
        .global _start
        .type _start,%function
_start:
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
