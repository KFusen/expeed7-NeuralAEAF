import binascii
import pathlib
import struct

src = pathlib.Path("/tmp/rel0463_p1_partC_out/Z8BRPPL.BIN")
dst = pathlib.Path("/tmp/rel0463_p1_partC_out/Z8BRPPL_mode1_selftest.bin")
b = bytearray(src.read_bytes())
struct.pack_into("<I", b, 0x1C, 7)
struct.pack_into("<I", b, 0xFFC, 0)
crc = binascii.crc32(bytes(b[:0xFFC])) & 0xFFFFFFFF
struct.pack_into("<I", b, 0xFFC, crc)
dst.write_bytes(bytes(b))
print("wrote", dst, "crc", hex(crc))
