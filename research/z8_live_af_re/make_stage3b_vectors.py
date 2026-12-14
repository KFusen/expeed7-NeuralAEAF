#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate deterministic planar CHW -> 96x64x3 reference vectors for Stage 3B."""
from pathlib import Path

OUT = Path(__file__).resolve().parent
W, H = 384, 256


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def bilinear(plane, x_q16, y_q16):
    x0 = x_q16 >> 16
    y0 = y_q16 >> 16
    fx = x_q16 & 0xFFFF
    fy = y_q16 & 0xFFFF
    if x0 < 0:
        x0, fx = 0, 0
    if y0 < 0:
        y0, fy = 0, 0
    if x0 >= W - 1:
        x0, fx = W - 1, 0
    if y0 >= H - 1:
        y0, fy = H - 1, 0
    x1 = x0 + 1 if x0 + 1 < W else x0
    y1 = y0 + 1 if y0 + 1 < H else y0
    a = plane[y0 * W + x0]
    b = plane[y0 * W + x1]
    c = plane[y1 * W + x0]
    d = plane[y1 * W + x1]
    s = (a * (65536 - fx) * (65536 - fy) + b * fx * (65536 - fy) +
         c * (65536 - fx) * fy + d * fx * fy)
    return (s + (1 << 31)) >> 32


def main():
    planes = []
    for c in range(3):
        planes.append([(x * 3 + y * 5 + c * 7) & 0xFF for y in range(H) for x in range(W)])
    planar = b"".join(bytes(p) for p in planes)
    x0, y0, x1, y1 = 0, 0, W << 16, H << 16
    out = bytearray(96 * 64 * 3)
    for oy in range(64):
        sy = y0 + ((2 * oy + 1) * (y1 - y0)) // 128
        for ox in range(96):
            sx = x0 + ((2 * ox + 1) * (x1 - x0)) // 192
            for c in range(3):
                out[(oy * 96 + ox) * 3 + c] = clamp(bilinear(planes[c], sx, sy), 0, 255)
    (OUT / "stage3b_planar.bin").write_bytes(planar)
    (OUT / "stage3b_planar_expected.bin").write_bytes(out)
    print(len(planar), len(out))


if __name__ == "__main__":
    main()
