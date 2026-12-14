        .section .rodata
        .balign 16
        .global samples_data
samples_data:
        .incbin "vectors/samples.bin"
        .balign 16
        .global expected_data
expected_data:
        .incbin "vectors/expected.bin"
        .balign 16
        .global policy_data
policy_data:
        .incbin "vectors/policy.bin"
        .balign 16
        .global expected_crc_data
expected_crc_data:
        .incbin "vectors/expected_crc.bin"
        .section .note.GNU-stack,"",%progbits
