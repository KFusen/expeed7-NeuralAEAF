/*
 * Stage L2-T1 Part B: execute the real linked deadband trampoline on ARM64
 * EL1 and capture w20, w13, NZCV and two sentinel registers.
 *
 * The trampoline ends with "b 0x40DFBD70".  The harness temporarily replaces
 * that stock instruction with "ret", so the branch returns to this helper
 * after exactly the three trampoline instructions.  The trampoline itself is
 * never modified.
 *
 * u32 run_deadband_trampoline_test(u64 fn, u32 w13_in, u32 nzcv_in,
 *                                  u32 *nzcv_out, u32 *w20_out,
 *                                  u32 *w13_out, u32 *sentinel_out)
 */
        .text
        .balign 16
        .global run_deadband_trampoline_test
        .type   run_deadband_trampoline_test,%function
run_deadband_trampoline_test:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x19, x3                 /* nzcv_out */
        mov     x21, x4                 /* w20_out */
        mov     x22, x5                 /* w13_out */
        mov     x23, x6                 /* sentinel_out */
        mov     x9, x0                  /* function pointer */
        mov     w13, w1                 /* stock input */
        msr     nzcv, x2                /* known NZCV */
        mov     x10, #0x5A5A            /* sentinel 1 */
        mov     x11, #0xA5A5            /* sentinel 2 */
        blr     x9
        mrs     x12, nzcv
        str     w12, [x19]
        str     w20, [x21]
        str     w13, [x22]
        mov     w14, #0x5A5A
        cmp     w10, w14
        cset    w12, ne
        mov     w14, #0xA5A5
        cmp     w11, w14
        cset    w13, ne
        orr     w12, w12, w13
        str     w12, [x23]
        mov     w0, w12
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size   run_deadband_trampoline_test, .-run_deadband_trampoline_test

        .section .note.GNU-stack,"",%progbits
