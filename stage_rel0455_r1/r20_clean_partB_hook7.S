/*
 * Phase R19 Part B helpers: run the REAL linked Hook #7/#8 trampolines on
 * ARM64 EL1.
 *
 * The C caller patches the stock continuations to local markers for the
 * duration of each test, so the trampoline's tail branch returns here.
 *
 * Hook #7 (0x40E1F854, stock `bl 0x40E0DBE8`):
 *   The trampoline replays the displaced sort call (patched to a marker that
 *   returns the requested Nikon median M), then calls z8p_r16_grid_vote with
 *   N from the saved entry x0, buf = entry_sp + 0x390, x19 = ctx and
 *   outer_sp = entry_sp.  The helper places the caller's record buffer at
 *   sp+0x390 and the fake outer-frame T/desc words at sp+0x98 / sp+0xC0.
 *
 * Hook #8 (0x40DFFC78, stock `str w0, [x26, #0x0C]`):
 *   The helper enters with x26 = G and w0 = raw per-frame error; the
 *   trampoline returns the coasted error in w0 and replays the stock
 *   store.  The resume marker at 0x40E06CAC hands control back here.
 *
 * Both helpers preserve the exact entry NZCV and every GPR except the one
 * architecturally-visible result (w0 for the vote, x25 for the coast).
 */
        .text
        .balign 4
        .global run_hook6_test
        .type   run_hook6_test,%function
run_hook6_test:
        stp     x29, x30, [sp, #-16]!
        stp     x19, x20, [sp, #-16]!
        stp     x21, x22, [sp, #-16]!
        stp     x23, x24, [sp, #-16]!
        stp     x25, x26, [sp, #-16]!
        stp     x27, x28, [sp, #-16]!
        mov     x19, x0
        sub     sp, sp, #0x200
        ldr     x9, [x19, #24]           /* cand26 */
        str     x9, [sp, #0x78]          /* -> trampoline [sp, #0x178] */
        ldr     x9, [x19, #8]            /* ctx -> x26 */
        mov     x26, x9
        ldr     w9, [x19, #48]           /* alias_count -> w24 */
        mov     w24, w9
        ldr     w9, [x19, #52]           /* mode -> w20 */
        mov     w20, w9
        ldr     w9, [x19, #56]           /* nzcv_in */
        msr     nzcv, x9
        ldr     x1,  [x19, #16]          /* pool: real caller x1 */
        ldr     x9,  [x19, #0]           /* fn */
        blr     x9
        ldr     x10, [x19, #32]          /* out_w8 */
        str     w8, [x10]
        ldr     x10, [x19, #40]          /* out_nzcv */
        mrs     x9, nzcv
        str     w9, [x10]
        add     sp, sp, #0x200
        ldp     x27, x28, [sp], #16
        ldp     x25, x26, [sp], #16
        ldp     x23, x24, [sp], #16
        ldp     x21, x22, [sp], #16
        ldp     x19, x20, [sp], #16
        ldp     x29, x30, [sp], #16
        ret
        .size   run_hook6_test, .-run_hook6_test

/*
 * u64 run_mode_tap_test(u64 fn, u64 result, u64 af, u32 mode, u32 nzcv_in,
 *                       u32 *out_w8, u32 *out_nzcv, u32 *out_preserved)
 */
        .balign 4
        .global run_mode_tap_test
        .type   run_mode_tap_test,%function
run_mode_tap_test:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x9, x0
        mov     x20, x1
        mov     x19, x2
        mov     w8, w3
        msr     nzcv, x4
        mov     x21, x5
        mov     x22, x6
        mov     x23, x7
        blr     x9
        str     w8, [x21]
        mrs     x10, nzcv
        str     w10, [x22]
        mov     w10, #0
        cmp     x19, x2
        cset    w11, ne
        orr     w10, w10, w11
        cmp     x20, x1
        cset    w11, ne
        orr     w10, w10, w11
        str     w10, [x23]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size   run_mode_tap_test, .-run_mode_tap_test

/*
 * struct r16_vote_args {
 *     u64 fn;          // +0
 *     u64 ctx;         // +8   -> x19
 *     u64 buf;         // +16  source record buffer
 *     u64 out_regs;    // +24  u64[30]
 *     u64 out_nzcv;    // +32  u32
 *     u64 resume_flag; // +40  marker writes 0x5A5A
 *     u64 sort_flag;   // +48  marker writes 0x5A5A
 *     u32 count;       // +56  -> w0
 *     u32 nzcv_in;     // +60
 *     u64 sentinel;    // +64
 *     u64 driver_sp;   // +72  internal
 *     u32 buf_bytes;   // +80
 *     u32 median;      // +84  sort marker return
 *     u64 tptr;        // +88  -> outer+0x98
 *     u64 desc;        // +96  -> outer+0xC0
 * };
 */
        .balign 4
        .global run_vote_test
        .type   run_vote_test,%function
run_vote_test:
        stp     x29, x30, [sp, #-16]!
        stp     x19, x20, [sp, #-16]!
        stp     x21, x22, [sp, #-16]!
        stp     x23, x24, [sp, #-16]!
        stp     x25, x26, [sp, #-16]!
        stp     x27, x28, [sp, #-16]!
        mov     x21, x0                  /* args */
        mov     x12, sp
        str     x12, [x21, #72]          /* driver_sp */
        sub     sp, sp, #0x1000

        /* Copy the caller's record buffer to entry_sp + 0x390. */
        ldr     x2, [x21, #16]
        add     x3, sp, #0x390
        ldr     w4, [x21, #80]
.Lvote_copy:
        cbz     w4, .Lvote_copied
        ldp     x5, x6, [x2], #16
        stp     x5, x6, [x3], #16
        subs    w4, w4, #16
        b.gt    .Lvote_copy
.Lvote_copied:
        /* Fake outer frame: live T pointer and stack descriptor. */
        ldr     x5, [x21, #88]
        str     x5, [sp, #0x98]
        ldr     x5, [x21, #96]
        str     x5, [sp, #0xC0]

        /* Park the args pointer, median and resume target. */
        ldr     x6, =0x45149000
        str     x21, [x6]
        ldr     w7, [x21, #84]
        str     w7, [x6, #0x10]
        ldr     x6, =0x45149008
        adr     x7, .Lvote_after
        str     x7, [x6]

        /* Park fn/nzcv on our frame, then set sentinels. */
        ldr     x5, [x21, #0]
        str     x5, [sp, #0xFE0]
        ldr     w5, [x21, #60]
        str     w5, [sp, #0xFE8]

        /* Sentinels for every GPR except w0 (count) and x19 (ctx). */
        ldr     x30, [x21, #64]
        add     x1,  x30, #1
        add     x2,  x30, #2
        add     x3,  x30, #3
        add     x4,  x30, #4
        add     x5,  x30, #5
        add     x6,  x30, #6
        add     x7,  x30, #7
        add     x8,  x30, #8
        add     x9,  x30, #9
        add     x10, x30, #10
        add     x11, x30, #11
        add     x12, x30, #12
        add     x13, x30, #13
        add     x14, x30, #14
        add     x15, x30, #15
        add     x16, x30, #16
        add     x17, x30, #17
        add     x18, x30, #18
        add     x20, x30, #20
        add     x21, x30, #21
        add     x22, x30, #22
        add     x23, x30, #23
        add     x24, x30, #24
        add     x25, x30, #25
        add     x26, x30, #26
        add     x27, x30, #27
        add     x28, x30, #28
        add     x29, x30, #29
        ldr     x30, =0x45149000         /* args (x30 is not checked) */
        ldr     x30, [x30]
        ldr     w0, [x30, #56]           /* count -> w0 */
        ldr     x19, [x30, #8]           /* ctx  -> x19 */
        add     x1, sp, #0x390           /* exact stock sort buffer (x1) */
        ldr     x30, [sp, #0xFE8]        /* nzcv */
        msr     nzcv, x30
        ldr     x30, [sp, #0xFE0]        /* fn */
        blr     x30

.Lvote_after:
        ldr     x30, =0x45149000
        ldr     x30, [x30]              /* args */
        ldr     x30, [x30, #24]         /* out_regs */
        stp     x0,  x1,  [x30, #0]
        stp     x2,  x3,  [x30, #16]
        stp     x4,  x5,  [x30, #32]
        stp     x6,  x7,  [x30, #48]
        stp     x8,  x9,  [x30, #64]
        stp     x10, x11, [x30, #80]
        stp     x12, x13, [x30, #96]
        stp     x14, x15, [x30, #112]
        stp     x16, x17, [x30, #128]
        stp     x18, x19, [x30, #144]
        stp     x20, x21, [x30, #160]
        stp     x22, x23, [x30, #176]
        stp     x24, x25, [x30, #192]
        stp     x26, x27, [x30, #208]
        stp     x28, x29, [x30, #224]

        ldr     x9, =0x45149000
        ldr     x9, [x9]
        ldr     x10, [x9, #32]          /* out_nzcv */
        mrs     x11, nzcv
        str     w11, [x10]
        ldr     x10, [x9, #72]          /* driver_sp */
        mov     sp, x10
        ldp     x27, x28, [sp], #16
        ldp     x25, x26, [sp], #16
        ldp     x23, x24, [sp], #16
        ldp     x21, x22, [sp], #16
        ldp     x19, x20, [sp], #16
        ldp     x29, x30, [sp], #16
        ret
        .size   run_vote_test, .-run_vote_test

/* Patched over 0x40E0DBE8 (the displaced grid sort).
 * imitates the real Nikon routine: sort ASCENDING by key and return the
 * lower-median rank N/2.  The C helper receives (w0 = N, x1 = buf) exactly
 * like the stock call. */
        .balign 4
        .global r19_vote_sort_marker
        .type   r19_vote_sort_marker,%function
r19_vote_sort_marker:
        stp     x29, x30, [sp, #-16]!
        bl      r19_mock_sort_ascending
        stp     x0, x1, [sp, #-16]!
        ldr     x9, =0x45149000
        ldr     x9, [x9]
        mov     w10, #0x5A5A
        str     w10, [x9, #48]
        ldp     x0, x1, [sp], #16
        ldp     x29, x30, [sp], #16
        ret
        .size   r19_vote_sort_marker, .-r19_vote_sort_marker

/* Patched over 0x40E1F858 for the duration of a vote test. */
        .balign 4
        .global r19_vote_resume_marker
        .type   r19_vote_resume_marker,%function
r19_vote_resume_marker:
        stp     x9, x10, [sp, #-16]!
        ldr     x9, =0x45149000
        ldr     x9, [x9]
        mov     w10, #0x5A5A
        str     w10, [x9, #40]
        ldr     x9, =0x45149008
        ldr     x30, [x9]
        ldp     x9, x10, [sp], #16
        br      x30
        .size   r19_vote_resume_marker, .-r19_vote_resume_marker

/*
 * struct r16_coast_args {
 *     u64 fn;          // +0
 *     u64 g;           // +8   -> x26
 *     u64 out_regs;    // +16  u64[30]
 *     u64 out_nzcv;    // +24  u32
 *     u64 resume_flag; // +32
 *     u64 out_stored;  // +40  u32 [g+0x0C]
 *     u32 raw_pos;     // +48  -> w0 (raw error)
 *     u32 nzcv_in;     // +52
 *     u64 sentinel;    // +56
 *     u64 driver_sp;   // +64  internal
 * };
 */
        .balign 4
        .global run_err_coast_test
        .type   run_err_coast_test,%function
run_err_coast_test:
        stp     x29, x30, [sp, #-16]!
        stp     x19, x20, [sp, #-16]!
        stp     x21, x22, [sp, #-16]!
        stp     x23, x24, [sp, #-16]!
        stp     x25, x26, [sp, #-16]!
        stp     x27, x28, [sp, #-16]!
        mov     x19, x0
        mov     x12, sp
        str     x12, [x19, #64]         /* driver_sp */

        ldr     x6, =0x45149000
        str     x19, [x6]
        ldr     x6, =0x45149008
        adr     x7, .Lcoast_after
        str     x7, [x6]

        ldr     x30, [x19, #56]         /* sentinel */
        add     x0,  x30, #0
        add     x1,  x30, #1
        add     x2,  x30, #2
        add     x3,  x30, #3
        add     x4,  x30, #4
        add     x5,  x30, #5
        add     x6,  x30, #6
        add     x7,  x30, #7
        add     x8,  x30, #8
        add     x9,  x30, #9
        add     x10, x30, #10
        add     x11, x30, #11
        add     x12, x30, #12
        add     x13, x30, #13
        add     x14, x30, #14
        add     x15, x30, #15
        add     x16, x30, #16
        add     x17, x30, #17
        add     x18, x30, #18
        add     x20, x30, #20
        add     x21, x30, #21
        add     x22, x30, #22
        add     x23, x30, #23
        add     x24, x30, #24
        add     x25, x30, #25
        add     x27, x30, #27
        add     x28, x30, #28
        add     x29, x30, #29
        ldr     x26, [x19, #8]          /* G */
        ldr     w0, [x19, #48]          /* raw error */
        ldr     w30, [x19, #52]
        msr     nzcv, x30
        ldr     x30, [x19, #0]
        blr     x30

.Lcoast_after:
        ldr     x30, =0x45149000
        ldr     x30, [x30]
        ldr     x30, [x30, #16]         /* out_regs */
        stp     x0,  x1,  [x30, #0]
        stp     x2,  x3,  [x30, #16]
        stp     x4,  x5,  [x30, #32]
        stp     x6,  x7,  [x30, #48]
        stp     x8,  x9,  [x30, #64]
        stp     x10, x11, [x30, #80]
        stp     x12, x13, [x30, #96]
        stp     x14, x15, [x30, #112]
        stp     x16, x17, [x30, #128]
        stp     x18, x19, [x30, #144]
        stp     x20, x21, [x30, #160]
        stp     x22, x23, [x30, #176]
        stp     x24, x25, [x30, #192]
        stp     x26, x27, [x30, #208]
        stp     x28, x29, [x30, #224]

        ldr     x9, =0x45149000
        ldr     x9, [x9]
        ldr     x10, [x9, #24]          /* out_nzcv */
        mrs     x11, nzcv
        str     w11, [x10]
        ldr     x10, [x9, #8]           /* G */
        ldr     w11, [x10, #0x0C]
        ldr     x10, [x9, #40]          /* out_stored */
        str     w11, [x10]
        ldr     x10, [x9, #64]          /* driver_sp */
        mov     sp, x10
        ldp     x27, x28, [sp], #16
        ldp     x25, x26, [sp], #16
        ldp     x23, x24, [sp], #16
        ldp     x21, x22, [sp], #16
        ldp     x19, x20, [sp], #16
        ldp     x29, x30, [sp], #16
        ret
        .size   run_err_coast_test, .-run_err_coast_test

/* Patched over 0x40E06CAC for the duration of a coast test. */
        .balign 4
        .global r19_err_resume_marker
        .type   r19_err_resume_marker,%function
r19_err_resume_marker:
        stp     x9, x10, [sp, #-16]!
        ldr     x9, =0x45149000
        ldr     x9, [x9]
        mov     w10, #0x5A5A
        str     w10, [x9, #32]
        ldr     x9, =0x45149008
        ldr     x30, [x9]
        ldp     x9, x10, [sp], #16
        br      x30
        .size   r19_err_resume_marker, .-r19_err_resume_marker

        .section .note.GNU-stack,"",%progbits
