import z, ai
ai.md.skipdata = True
ai.LO = 0x40160000
ai.HI = 0x41800000
tg = ai.collect_targets()
print(len(tg), "targets")
ai.run([(0xA03BD1DE8, 0xA03BD1DE8 + 0x2000, 'NP2K_global'),
        (0xA03BD4340, 0xA03BD4340 + 6 * 0x1A0, 'stream_tbl')],
       tg, 'abs_hits.txt')
