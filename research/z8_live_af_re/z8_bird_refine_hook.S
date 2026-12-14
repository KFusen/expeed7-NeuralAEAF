/*
 * Stage 3B hook trampoline, linked at 0x40BB9000.
 *
 * The patched site is 0x40DFF680 (original: mov x0,x20 / e00314aa).
 * Called by BL, so LR=0x40DFF684.  Saves x0..x30 and q0..q31, calls the C
 * telemetry handler with (x20=result, x19=AF state), restores every register,
 * replays the displaced instruction, and returns to 0x40DFF684.
 */
        .text
        .section .text.entry,"ax",%progbits
        .balign 16
        .global z8_br_hook_trampoline
        .type z8_br_hook_trampoline,%function
z8_br_hook_trampoline:
        sub     sp, sp, #0x300

        stp     q0,  q1,  [sp, #0x000]
        stp     q2,  q3,  [sp, #0x020]
        stp     q4,  q5,  [sp, #0x040]
        stp     q6,  q7,  [sp, #0x060]
        stp     q8,  q9,  [sp, #0x080]
        stp     q10, q11, [sp, #0x0A0]
        stp     q12, q13, [sp, #0x0C0]
        stp     q14, q15, [sp, #0x0E0]
        stp     q16, q17, [sp, #0x100]
        stp     q18, q19, [sp, #0x120]
        stp     q20, q21, [sp, #0x140]
        stp     q22, q23, [sp, #0x160]
        stp     q24, q25, [sp, #0x180]
        stp     q26, q27, [sp, #0x1A0]
        stp     q28, q29, [sp, #0x1C0]
        stp     q30, q31, [sp, #0x1E0]

        str     x9,       [sp, #0x2F8]
        add     x9, sp, #0x200
        stp     x0,  x1,  [x9, #0x000]
        stp     x2,  x3,  [x9, #0x010]
        stp     x4,  x5,  [x9, #0x020]
        stp     x6,  x7,  [x9, #0x030]
        stp     x8,  x9,  [x9, #0x040]
        stp     x10, x11, [x9, #0x050]
        stp     x12, x13, [x9, #0x060]
        stp     x14, x15, [x9, #0x070]
        stp     x16, x17, [x9, #0x080]
        stp     x18, x19, [x9, #0x090]
        stp     x20, x21, [x9, #0x0A0]
        stp     x22, x23, [x9, #0x0B0]
        stp     x24, x25, [x9, #0x0C0]
        stp     x26, x27, [x9, #0x0D0]
        stp     x28, x29, [x9, #0x0E0]
        str     x30,      [x9, #0x0F0]

        mov     x0, x20
        mov     x1, x19
        bl      z8_br_hook_handler

        add     x9, sp, #0x200
        ldr     x30,      [x9, #0x0F0]
        ldp     x28, x29, [x9, #0x0E0]
        ldp     x26, x27, [x9, #0x0D0]
        ldp     x24, x25, [x9, #0x0C0]
        ldp     x22, x23, [x9, #0x0B0]
        ldp     x20, x21, [x9, #0x0A0]
        ldp     x18, x19, [x9, #0x090]
        ldp     x16, x17, [x9, #0x080]
        ldp     x14, x15, [x9, #0x070]
        ldp     x12, x13, [x9, #0x060]
        ldp     x10, x11, [x9, #0x050]
        ldp     x8,  x9,  [x9, #0x040]
        ldp     x6,  x7,  [x9, #0x030]
        ldp     x4,  x5,  [x9, #0x020]
        ldp     x2,  x3,  [x9, #0x010]
        ldp     x0,  x1,  [x9, #0x000]
        ldr     x9,       [sp, #0x2F8]

        ldp     q30, q31, [sp, #0x1E0]
        ldp     q28, q29, [sp, #0x1C0]
        ldp     q26, q27, [sp, #0x1A0]
        ldp     q24, q25, [sp, #0x180]
        ldp     q22, q23, [sp, #0x160]
        ldp     q20, q21, [sp, #0x140]
        ldp     q18, q19, [sp, #0x120]
        ldp     q16, q17, [sp, #0x100]
        ldp     q14, q15, [sp, #0x0E0]
        ldp     q12, q13, [sp, #0x0C0]
        ldp     q10, q11, [sp, #0x0A0]
        ldp     q8,  q9,  [sp, #0x080]
        ldp     q6,  q7,  [sp, #0x060]
        ldp     q4,  q5,  [sp, #0x040]
        ldp     q2,  q3,  [sp, #0x020]
        ldp     q0,  q1,  [sp, #0x000]

        add     sp, sp, #0x300
        mov     x0, x20
        ret
        .size z8_br_hook_trampoline, .-z8_br_hook_trampoline
        .section .note.GNU-stack,"",%progbits
