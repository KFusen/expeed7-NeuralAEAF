/*
 * 04.57.00 R22 Part B: execute the real linked 0x40E0EB30 Hook #9
 * trampoline on ARM64 EL1.
 *
 * u64 run_rev_brake_test(u64 fn, u64 arg, u64 out)
 *
 * The harness has already patched 0x40DB3F90 to `mov w0,#1000; ret` and the
 * stock focus-limiter clamp 0x40E0F0D8 to `mov w0,#0x5A; ret`.  The real
 * trampoline tail-branches that stub, whose `ret` comes back here because the
 * site word is a BL and x30 is preserved by the trampoline.  out[0] receives
 * the stub tag, proving the tail-call ran.
 */
        .text
        .balign 16
        .global run_rev_brake_test
        .type   run_rev_brake_test,%function
run_rev_brake_test:
        stp     x29, x30, [sp, #-0x30]!
        mov     x29, sp
        stp     x19, x20, [sp, #0x10]
        str     x21, [sp, #0x20]
        mov     x19, x0                 /* trampoline VA */
        mov     x20, x1                 /* arg            */
        mov     x21, x2                 /* out            */
        mov     x0, x20
        blr     x19
        str     w0, [x21]
        ldr     x21, [sp, #0x20]
        ldp     x19, x20, [sp, #0x10]
        ldp     x29, x30, [sp], #0x30
        ret
        .size   run_rev_brake_test, .-run_rev_brake_test

        .section .note.GNU-stack,"",%progbits
