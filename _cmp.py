import zlib, lzma
d = open('/tmp/land5.bin', 'rb').read()
print('bytes', len(d))
print('zlib', len(zlib.compress(d, 9)))
print('lzma', len(lzma.compress(d, preset=9)))
print('zeros', d.count(0))
