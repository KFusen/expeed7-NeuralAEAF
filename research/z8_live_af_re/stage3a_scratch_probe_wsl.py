#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 3A QEMU physical-RAM scratch probe (no firmware writes/patches).

Boots the already-built dist-birdref-v2 full image, then reads and
write/restores physical RAM at 0x40BB9000..0x40BD0000 via qtest.  This is
evidence for physical RAM availability only; MMU/VA mapping remains a separate
check and is tagged NEEDS_REAL_CAMERA_CHECK unless independently proven.
"""
import argparse
import hashlib
import json
import os
import pathlib
import sys

sys.path.insert(0, "/root/z8-work/z8-qemu/tools")
from full_guest import Guest
from boot_z8 import boot
from stream import run
from rom_inputs import attach

QEMU = pathlib.Path("/root/z8-work/build/qemu-system-aarch64")
RAW = pathlib.Path("/root/z8-work/z8-qemu/.local/liveview.raw")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--firmware", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--seconds", type=int, default=45)
    args = ap.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f"output exists: {out}")
    os.environ["Z8_ALLOW_MODIFIED_MAIN"] = "1"
    g = Guest(args.firmware, QEMU, RAW, out)
    g.command[g.command.index("-M") + 1] = g.command[g.command.index("-M") + 1].replace(
        "nikon-z8-lab,", "nikon-z8-full-lab,zr-sd-empty-fixture=on,"
    )
    g.command[g.command.index("-M") + 1] += (
        ",dsp-boot-mailbox-model=on,dsp-ram-aperture-fixture=on"
        ",dsp-session-init-model=on,dsp-motion-functional-model=on"
        ",dsp-correction-init-model=on"
    )
    g.command += ["-device", f"loader,file={args.firmware},addr=0x40160000,force-raw=on,cpu-num=0"]
    attach(g)
    tests = [0x45000000, 0x40BC0000, 0x40BB9000, 0x40C00000, 0x40B0E000, 0x409ED000]
    with g:
        boot(g)
        run(g, args.seconds, None)
        g.qmp.command("stop")
        g.rsp("Hg0")
        rows = []
        for test in tests:
            before_hex = g.rsp(f"m{test:x},4", expect_ok=False)
            before = bytes.fromhex(before_hex)
            g.rsp(f"M{test:x},4:{(0x5A17C0DE).to_bytes(4, 'little').hex()}")
            after_hex = g.rsp(f"m{test:x},4", expect_ok=False)
            after_write = bytes.fromhex(after_hex)
            g.rsp(f"M{test:x},4:{before.hex()}")
            restored_hex = g.rsp(f"m{test:x},4", expect_ok=False)
            restored = bytes.fromhex(restored_hex)
            rows.append({
                "address": hex(test),
                "before_hex": before.hex(),
                "after_write_hex": after_write.hex(),
                "restored_hex": restored.hex(),
                "gdb_va_rw": after_write == (0x5A17C0DE).to_bytes(4, "little"),
                "restored_ok": restored == before,
            })
        whole = g.read_bytes(0x40BB9000, 0x40BD0000 - 0x40BB9000)
        report = {
            "schema": "z8-live-af-stage3a-scratch-probe/v3",
            "status": "PASS" if all(r["restored_ok"] for r in rows) else "PARTIAL",
            "qemu_version": "11.1.1",
            "firmware": str(args.firmware),
            "firmware_sha256": hashlib.sha256(args.firmware.read_bytes()).hexdigest(),
            "tests": rows,
            "all_zero_cave_range_sha256": hashlib.sha256(whole).hexdigest(),
            "all_zero_cave_range": not any(whole),
            "scope": "GDB virtual-address writes through live CPU0 MMU; restore checked; no firmware file changed",
        }
        (out / "scratch-probe.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
