/* Freestanding qemu-aarch64 entry and GP-preservation wrapper. */
        .text
        .section .text.start,"ax",%progbits
        .balign 16
        .global _start
        .type _start,%function
_start:
        bl      qemu_main
        mov     x8, #93
        svc     #0
        brk     #0
        .size _start, .-_start

        .section .text.test,"ax",%progbits
        .balign 16
        .global z8_test_trampoline_call
        .type z8_test_trampoline_call,%function
z8_test_trampoline_call:
        stp     x29, x30, [sp, #-32]!
        mov     x20, x0
        mov     x19, x1

        mov     x1,  #0x1111
        mov     x2,  #0x2222
        mov     x3,  #0x3333
        mov     x4,  #0x4444
        mov     x5,  #0x5555
        mov     x6,  #0x6666
        mov     x7,  #0x7777
        mov     x8,  #0x8888
        mov     x9,  #0x9999
        mov     x10, #0xAAAA
        mov     x11, #0xBBBB
        mov     x12, #0xCCCC
        mov     x13, #0xDDDD
        mov     x14, #0xEEEE
        mov     x15, #0xFFFF
        mov     x16, #0x1234
        mov     x17, #0x5678
        mov     x18, #0x9ABC
        mov     x21, #0x1112
        mov     x22, #0x2223
        mov     x23, #0x3334
        mov     x24, #0x4445
        mov     x25, #0x5556
        mov     x26, #0x6667
        mov     x27, #0x7778
        mov     x28, #0x8889
        mov     x29, #0x999A
        str     x9, [sp, #16]
        str     x19, [sp, #24]

        movi    v0.16b, #0
        movi    v1.16b, #1
        movi    v2.16b, #2
        movi    v3.16b, #3
        movi    v4.16b, #4
        movi    v5.16b, #5
        movi    v6.16b, #6
        movi    v7.16b, #7
        movi    v8.16b, #8
        movi    v9.16b, #9
        movi    v10.16b, #10
        movi    v11.16b, #11
        movi    v12.16b, #12
        movi    v13.16b, #13
        movi    v14.16b, #14
        movi    v15.16b, #15
        movi    v16.16b, #16
        movi    v17.16b, #17
        movi    v18.16b, #18
        movi    v19.16b, #19
        movi    v20.16b, #20
        movi    v21.16b, #21
        movi    v22.16b, #22
        movi    v23.16b, #23
        movi    v24.16b, #24
        movi    v25.16b, #25
        movi    v26.16b, #26
        movi    v27.16b, #27
        movi    v28.16b, #28
        movi    v29.16b, #29
        movi    v30.16b, #30
        movi    v31.16b, #31

        bl      z8_br_hook_trampoline

        mov     x9, #0x1111
        cmp     x1, x9
        b.ne    1f
        mov     x9, #0x2222
        cmp     x2, x9
        b.ne    1f
        mov     x9, #0x3333
        cmp     x3, x9
        b.ne    1f
        mov     x9, #0x4444
        cmp     x4, x9
        b.ne    1f
        mov     x9, #0x5555
        cmp     x5, x9
        b.ne    1f
        mov     x9, #0x6666
        cmp     x6, x9
        b.ne    1f
        mov     x9, #0x7777
        cmp     x7, x9
        b.ne    1f
        mov     x9, #0x8888
        cmp     x8, x9
        b.ne    1f
        mov     x9, #0xAAAA
        cmp     x10, x9
        b.ne    1f
        mov     x9, #0xBBBB
        cmp     x11, x9
        b.ne    1f
        mov     x9, #0xCCCC
        cmp     x12, x9
        b.ne    1f
        mov     x9, #0xDDDD
        cmp     x13, x9
        b.ne    1f
        mov     x9, #0xEEEE
        cmp     x14, x9
        b.ne    1f
        mov     x9, #0xFFFF
        cmp     x15, x9
        b.ne    1f
        mov     x9, #0x1234
        cmp     x16, x9
        b.ne    1f
        mov     x9, #0x5678
        cmp     x17, x9
        b.ne    1f
        mov     x9, #0x9ABC
        cmp     x18, x9
        b.ne    1f
        mov     x9, #0x1112
        cmp     x21, x9
        b.ne    1f
        mov     x9, #0x2223
        cmp     x22, x9
        b.ne    1f
        mov     x9, #0x3334
        cmp     x23, x9
        b.ne    1f
        mov     x9, #0x4445
        cmp     x24, x9
        b.ne    1f
        mov     x9, #0x5556
        cmp     x25, x9
        b.ne    1f
        mov     x9, #0x6667
        cmp     x26, x9
        b.ne    1f
        mov     x9, #0x7778
        cmp     x27, x9
        b.ne    1f
        mov     x9, #0x8889
        cmp     x28, x9
        b.ne    1f
        mov     x9, #0x999A
        cmp     x29, x9
        b.ne    1f

        umov    w9, v0.b[0]
        cmp     w9, #0
        b.ne    1f
        movi    v0.16b, #1
        umov    w9, v1.b[0]
        cmp     w9, #1
        b.ne    1f
        movi    v0.16b, #2
        umov    w9, v2.b[0]
        cmp     w9, #2
        b.ne    1f
        movi    v0.16b, #3
        umov    w9, v3.b[0]
        cmp     w9, #3
        b.ne    1f
        movi    v0.16b, #4
        umov    w9, v4.b[0]
        cmp     w9, #4
        b.ne    1f
        movi    v0.16b, #5
        umov    w9, v5.b[0]
        cmp     w9, #5
        b.ne    1f
        movi    v0.16b, #6
        umov    w9, v6.b[0]
        cmp     w9, #6
        b.ne    1f
        movi    v0.16b, #7
        umov    w9, v7.b[0]
        cmp     w9, #7
        b.ne    1f
        movi    v0.16b, #8
        umov    w9, v8.b[0]
        cmp     w9, #8
        b.ne    1f
        movi    v0.16b, #9
        umov    w9, v9.b[0]
        cmp     w9, #9
        b.ne    1f
        movi    v0.16b, #10
        umov    w9, v10.b[0]
        cmp     w9, #10
        b.ne    1f
        movi    v0.16b, #11
        umov    w9, v11.b[0]
        cmp     w9, #11
        b.ne    1f
        movi    v0.16b, #12
        umov    w9, v12.b[0]
        cmp     w9, #12
        b.ne    1f
        movi    v0.16b, #13
        umov    w9, v13.b[0]
        cmp     w9, #13
        b.ne    1f
        movi    v0.16b, #14
        umov    w9, v14.b[0]
        cmp     w9, #14
        b.ne    1f
        movi    v0.16b, #15
        umov    w9, v15.b[0]
        cmp     w9, #15
        b.ne    1f
        movi    v0.16b, #16
        umov    w9, v16.b[0]
        cmp     w9, #16
        b.ne    1f
        movi    v0.16b, #17
        umov    w9, v17.b[0]
        cmp     w9, #17
        b.ne    1f
        movi    v0.16b, #18
        umov    w9, v18.b[0]
        cmp     w9, #18
        b.ne    1f
        movi    v0.16b, #19
        umov    w9, v19.b[0]
        cmp     w9, #19
        b.ne    1f
        movi    v0.16b, #20
        umov    w9, v20.b[0]
        cmp     w9, #20
        b.ne    1f
        movi    v0.16b, #21
        umov    w9, v21.b[0]
        cmp     w9, #21
        b.ne    1f
        movi    v0.16b, #22
        umov    w9, v22.b[0]
        cmp     w9, #22
        b.ne    1f
        movi    v0.16b, #23
        umov    w9, v23.b[0]
        cmp     w9, #23
        b.ne    1f
        movi    v0.16b, #24
        umov    w9, v24.b[0]
        cmp     w9, #24
        b.ne    1f
        movi    v0.16b, #25
        umov    w9, v25.b[0]
        cmp     w9, #25
        b.ne    1f
        movi    v0.16b, #26
        umov    w9, v26.b[0]
        cmp     w9, #26
        b.ne    1f
        movi    v0.16b, #27
        umov    w9, v27.b[0]
        cmp     w9, #27
        b.ne    1f
        movi    v0.16b, #28
        umov    w9, v28.b[0]
        cmp     w9, #28
        b.ne    1f
        movi    v0.16b, #29
        umov    w9, v29.b[0]
        cmp     w9, #29
        b.ne    1f
        movi    v0.16b, #30
        umov    w9, v30.b[0]
        cmp     w9, #30
        b.ne    1f
        movi    v0.16b, #31
        umov    w9, v31.b[0]
        cmp     w9, #31
        b.ne    1f

        ldr     x9, [sp, #16]
        mov     x8, #0x9999
        cmp     x9, x8
        b.ne    1f
        ldr     x9, [sp, #24]
        cmp     x19, x9
        b.ne    1f
        cmp     x0, x20
        b.ne    1f
        mov     w0, #0
        b       2f
1:
        mov     w0, #1
2:
        ldp     x29, x30, [sp], #32
        ret
        .size z8_test_trampoline_call, .-z8_test_trampoline_call
        .section .note.GNU-stack,"",%progbits
