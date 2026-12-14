#!/usr/bin/env python3
"""Convert the Part C PPM frame dumps into the requested PNG paths."""
import pathlib
import sys

sys.path.insert(0, "/root/z8-work/z8-qemu/tools")
from control import png_from_ppm  # noqa: E402

OUT = pathlib.Path("/tmp/rel0462_p1_partC_out")
DEST = pathlib.Path(
    "/mnt/c/Users/chyfa/.gemini/antigravity/brain/"
    "e83fa39a-f437-45a1-82e2-a1cdff079139")
DEST.mkdir(parents=True, exist_ok=True)
for src, dst in (("current.ppm", "rel0462_p1_liveview.png"),
                 ("final.ppm", "rel0462_p1_final.png")):
    data = png_from_ppm(OUT / src)
    (DEST / dst).write_bytes(data)
    print(dst, len(data), "bytes")
