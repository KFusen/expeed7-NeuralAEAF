import zlib, lzma
for name, sec in [('veto', '.rodata.z8_probe_veto_blob'),
                  ('slim', '.rodata.z8_probe_slim_blob')]:
    fn = '/tmp/%s.bin' % name
    d = open(fn, 'rb').read()
    print(name, 'bytes', len(d), 'zlib', len(zlib.compress(d, 9)),
          'lzma', len(lzma.compress(d, preset=9)), 'zeros', d.count(0))
