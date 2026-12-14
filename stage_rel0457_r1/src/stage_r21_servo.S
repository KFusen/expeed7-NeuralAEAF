/*
 * 04.57.00 R21 Part B: execute the real linked 0x40E0E810 trampoline on
 * ARM64 EL1 and capture the branch target tag, the output record, the status
 * byte and GPR preservation.
 *
 * The Part B stub temporarily patches the three continuation entry points:
 *   0x40E0E820  HOLD        -> strb wzr,[x20]; mov w0,#0x10; ret
 *   0x40E0EA40  PASSTHROUGH -> mov w8,#1; strb w8,[x20]; mov w0,#0x20; ret
 *   0x40E0EA5C  DAMPED      -> mov w0,#0x30; ret
 * The trampoline itself is never modified; its RESTORE_ALL restores the
 * caller's x30, so each patched `ret` returns here.
 *
 * u32 run_static_servo_test(u64 fn, u32 abs, u32 sgn, u32 f, u32 cur_ms,
 *                           u64 x25, u64 x19, u64 x20, u64 x22,
 *                           u32 *out)
 * out[0]=tag, out[1]=[x19], out[2]=[x19+4], out[3]=[x19+8],
 * out[4]=[x20] byte, out[5]=preservation mismatch mask.
 */
        .text
        .balign 16
        .global run_static_servo_test
        .type   run_static_servo_test,%function
run_static_servo_test:
        stp     x29, x30, [sp, #-0x80]!
        mov     x29, sp
        stp     x19, x20, [sp, #0x10]
        stp     x21, x22, [sp, #0x20]
        stp     x23, x24, [sp, #0x30]
        stp     x25, x26, [sp, #0x40]
        stp     x27, x28, [sp, #0x50]

        mov     x13, #0x8400
        movk    x13, #0x4510, lsl #16
        mov     w14, #0x1111
        str     w14, [x13]

        mov     x10, x0                 /* fn                         */
        mov     w23, w1                 /* abs                        */
        mov     w24, w2                 /* signed                     */
        mov     w26, w3                 /* f_q8                       */
        mov     w28, w4                 /* cur_ms                     */
        mov     x21, x5                 /* fake x25 global            */
        mov     x19, x6                 /* output record              */
        mov     x20, x7                 /* status byte                */
        ldr     x22, [x29, #0x80]       /* caller x22                 */
        ldr     x27, [x29, #0x88]       /* out[]                      */
        str     x19, [x29, #0x60]       /* expected output record     */
        str     x20, [x29, #0x68]       /* expected status pointer    */

        sub     sp, sp, #0x40
        str     w24, [sp, #0x20]        /* caller sp + 0x20           */
        mov     x25, x21
        mov     w8, w23
        mov     w9, w26
        mov     w14, #0x2222
        str     w14, [x13]
        blr     x10
        mov     x13, #0x8400
        movk    x13, #0x4510, lsl #16
        mov     w14, #0x3333
        str     w14, [x13]
        add     sp, sp, #0x40

        str     w0, [x27, #0x00]
        ldr     w10, [x19, #0x00]
        str     w10, [x27, #0x04]
        ldr     w10, [x19, #0x04]
        str     w10, [x27, #0x08]
        ldr     w10, [x19, #0x08]
        str     w10, [x27, #0x0C]
        ldrb    w10, [x20]
        str     w10, [x27, #0x10]

        /* Preservation: x19/x20/x25 must still equal the helper's saved
         * values and x22 must equal the caller's x22. */
        mov     w11, #0
        ldr     x12, [x29, #0x60]
        cmp     x19, x12
        cset    w12, ne
        orr     w11, w11, w12
        ldr     x12, [x29, #0x68]
        cmp     x20, x12
        cset    w12, ne
        orr     w11, w11, w12, lsl #1
        cmp     x25, x21
        cset    w12, ne
        orr     w11, w11, w12, lsl #2
        ldr     x12, [x29, #0x80]
        cmp     x22, x12
        cset    w12, ne
        orr     w11, w11, w12, lsl #5
        str     w11, [x27, #0x14]

        mov     w14, #0x4444
        str     w14, [x13]
        ldp     x27, x28, [sp, #0x50]
        ldp     x25, x26, [sp, #0x40]
        ldp     x23, x24, [sp, #0x30]
        ldp     x21, x22, [sp, #0x20]
        ldp     x19, x20, [sp, #0x10]
        ldp     x29, x30, [sp], #0x80
        mov     w14, #0x5555
        str     w14, [x13]
        ret
        .size   run_static_servo_test, .-run_static_servo_test

        .section .note.GNU-stack,"",%progbits
