import pathlib
import sys

p = pathlib.Path("stage_rel0464_np2k/r20_clean_partB_el1_stub.c")
t = p.read_text(encoding="utf-8")


def rep(old, new, count=1):
    global t
    n = t.count(old)
    if n != count:
        raise SystemExit("count %d want %d: %s" % (n, count, old[:120]))
    t = t.replace(old, new)


# 1. People face fixture now lives in P0 (P3 is a native eye).
rep('''    /* P3 is the face actually requested by the caller. */
    {
        u64 p = B2_RESULT_VA + rec + 0x20u + 3u * 0x14u;
        put16m(p + 0x04u, (u16)cx);''',
    '''    /* P0 is the face actually requested by the caller (P3 is a native eye
     * and would make b2_people_task_impl yield before any DDR work). */
    {
        u64 p = B2_RESULT_VA + rec + 0x20u + 0u * 0x14u;
        put16m(p + 0x00u, 1u);
        put16m(p + 0x04u, (u16)cx);''')

# 2. R10 expanded crop follows the P0 upper-head band.
rep('''            (x == 586u && y == 187u && w == 132u && h == 102u) ? 1u : 0u;''',
    '''            (x == 623u && y == 200u && w == 58u && h == 37u) ? 1u : 0u;''')

# 3. r460 native-P4 yield: drop the stale-anchor expectation.
rep('''         get32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS) == 0u &&
         get16m(CONTROL_VA + CTL_AF_R20_L5_P4CX) == 0u) ? 1u : 0u;''',
    '''         get32m(CONTROL_VA + CTL_AF_R20_L5_FLAGS) == 0u) ? 1u : 0u;''')

# 4. r20 land5 writeback sub-test: synthesize against the live P0 anchor,
#    because a live native P4 is now never written.
rep('''        put32m(CONTROL_VA + CTL_AF + 472u + 8u, 1u);
        put16m(CONTROL_VA + CTL_AF + 472u + 20u, 4072u);
        put16m(CONTROL_VA + CTL_AF + 472u + 22u, 2712u);
        put16m(CONTROL_VA + CTL_AF + 472u + 24u, 4070u);
        put16m(CONTROL_VA + CTL_AF + 472u + 26u, 2712u);
        put16m(CONTROL_VA + CTL_AF + 472u + 28u, 200u);
        put16m(CONTROL_VA + CTL_AF + 472u + 30u, 200u);''',
    '''        /* Native-Eye Yield: remove the live P4 and run the SYNTH path
         * against the live P0 anchor 4128,2752,897x897. */
        zero_bytes((void *)(uintptr_t)(RESULT_VA + 0x10u + 0x20u +
                                       4u * 0x14u), 0x14u);
        put32m(CONTROL_VA + CTL_AF + 472u + 8u, 2u);
        put16m(CONTROL_VA + CTL_AF + 472u + 20u, 4072u);
        put16m(CONTROL_VA + CTL_AF + 472u + 22u, 2712u);
        put16m(CONTROL_VA + CTL_AF + 472u + 24u, 4128u);
        put16m(CONTROL_VA + CTL_AF + 472u + 26u, 2752u);
        put16m(CONTROL_VA + CTL_AF + 472u + 28u, 897u);
        put16m(CONTROL_VA + CTL_AF + 472u + 30u, 897u);''')

p.write_text(t, encoding="utf-8", newline="")
print("stub patched")

p = pathlib.Path("stage_rel0464_np2k/r20_clean_partB_el1_wsl_direct.py")
t = p.read_text(encoding="utf-8")
old = '"3ad4bf8076ecd7e85fedfec3cb66f2f9bb783af8030d3c7cca101fc140efc601"'
new = '"2b95e73d2c9c6c47cff18bef3e16aa44acf3f5db2ca66f6be0f6a814508a407a"'
if old not in t:
    raise SystemExit("probe sha missing")
t = t.replace(old, new)
p.write_text(t, encoding="utf-8", newline="")
print("runner sha patched")
