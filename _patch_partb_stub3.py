import pathlib

p = pathlib.Path("stage_rel0464_np2k/r20_clean_partB_el1_stub.c")
t = p.read_text(encoding="utf-8")
old = '''        zero_bytes((void *)(uintptr_t)(RESULT_VA + 0x10u + 0x20u +
                                       4u * 0x14u), 0x14u);
        put32m(CONTROL_VA + CTL_AF + 472u + 8u, 2u);'''
new = '''        zero_bytes((void *)(uintptr_t)(RESULT_VA + 0x10u + 0x20u +
                                       4u * 0x14u), 0x14u);
        /* init_result_score seeded its box in P3; P3 is a native eye and
         * would block SYNTH, so move the anchor to P0. */
        put16m(RESULT_VA + 0x10u + 0x6Au, 1u);
        put16m(RESULT_VA + 0x10u + 0x24u, 4128u);
        put16m(RESULT_VA + 0x10u + 0x26u, 2752u);
        put16m(RESULT_VA + 0x10u + 0x28u, 897u);
        put16m(RESULT_VA + 0x10u + 0x2Au, 897u);
        put16m(RESULT_VA + 0x10u + 0x2Cu, 900u);
        put16m(RESULT_VA + 0x10u + 0x2Eu, 0u);
        put32m(CONTROL_VA + CTL_AF + 472u + 8u, 2u);'''
if old not in t:
    raise SystemExit("missing")
t = t.replace(old, new)
p.write_text(t, encoding="utf-8", newline="")
print("ok")
