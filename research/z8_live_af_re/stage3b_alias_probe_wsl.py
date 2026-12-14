#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 3A-3 QEMU CPU0 MMU/CPACR/RW probe.

Boots a temporary WSL /tmp main extracted from the read-only dist-birdref-v2
package.  The temporary copy has only the loader boundary changed to
0x40BCC000.  The protected package is never modified.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import struct
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, "/root/z8-work/z8-qemu/tools")
from full_guest import Guest
from boot_z8 import boot
from stream import run
from rom_inputs import attach

QEMU = pathlib.Path("/root/z8-work/build/qemu-system-aarch64")
RAW = pathlib.Path("/root/z8-work/z8-qemu/.local/liveview.raw")
BASE = 0x40160000
LOADER_OFF = 0x1024D8C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--extend", action="store_true")
    ap.add_argument("--seconds", type=int, default=45)
    args = ap.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f"output exists: {out}")
    sys.path.insert(0, "/mnt/c/Users/chyfa/.gemini/antigravity/scratch/z8-311-expeed7-models/repos/z8-452v3-toolkit/toolkit")
    from z8prores.package import Package
    pkg = Package(args.package.read_bytes())
    main = bytearray(pkg.eg[:-2])
    if args.extend:
        end = 0x40BD5000
        lo = 0xD2800008 | ((end & 0xFFFF) << 5)
        hi = 0xF2A00008 | (((end >> 16) & 0xFFFF) << 5)
        struct.pack_into("<II", main, LOADER_OFF, lo, hi)
    tmp = pathlib.Path("/tmp/stage3a3-main.bin")
    tmp.write_bytes(main)
    os.environ["Z8_ALLOW_MODIFIED_MAIN"] = "1"
    g = Guest(tmp, QEMU, RAW, out)
    g.command[g.command.index("-M") + 1] = g.command[g.command.index("-M") + 1].replace(
        "nikon-z8-lab,", "nikon-z8-full-lab,zr-sd-empty-fixture=on,"
    )
    g.command[g.command.index("-M") + 1] += (
        ",dsp-boot-mailbox-model=on,dsp-ram-aperture-fixture=on"
        ",dsp-session-init-model=on,dsp-motion-functional-model=on"
        ",dsp-correction-init-model=on"
    )
    g.command += ["-device", f"loader,file={tmp},addr=0x40160000,force-raw=on,cpu-num=0"]
    attach(g)
    hmp = {}
    gdb = {}
    tests = [0xA1010E000, 0xA0FFED000, 0xA101C0000, 0xA101C4000, 0xA101D0000, 0xA101D4000, 0xA101D5000]
    with g:
        boot(g)
        run(g, args.seconds, None)
        g.qmp.command("stop")
        for cmd in ("info registers", "info registers -a", "info all-registers", "info tlb", "info mem"):
            try:
                hmp[cmd] = g.qmp.hmp(cmd)
            except Exception as exc:
                hmp[cmd] = "ERROR " + repr(exc)
        for addr in tests:
            try:
                hmp[f"gva2gpa {addr:#x}"] = g.qmp.hmp(f"gva2gpa {addr:#x}")
            except Exception as exc:
                hmp[f"gva2gpa {addr:#x}"] = "ERROR " + repr(exc)
        features = {}
        for name in ("system-registers.xml",):
            offset = 0
            data = ""
            while True:
                try:
                    reply = g.rsp(f"qXfer:features:read:{name}:{offset:x},fff", expect_ok=False)
                except Exception as exc:
                    features[name] = "ERROR " + repr(exc)
                    break
                if not reply or reply[0] not in "lm":
                    features[name] = "ERROR " + repr(reply)
                    break
                payload = reply[1:]
                data += payload
                offset += len(payload)
                if reply[0] == "l" or not payload:
                    break
            features[name] = data
        hmp["system_register_features_xml"] = features

        # Read exact EL1 system registers from the QEMU gdb-stub XML numbering.
        sysregs = {}
        reg_by_name = {}
        xml = features.get("system-registers.xml", "")
        for m in re.finditer(r'<reg name="([^"]+)" bitsize="(\d+)" regnum="(\d+)"', xml):
            reg_by_name[m.group(1)] = (int(m.group(3)), int(m.group(2)))
        for name in ("CPACR_EL1", "SCTLR_EL1", "TTBR0_EL1", "TTBR1_EL1", "TCR_EL1", "MAIR_EL1"):
            if name not in reg_by_name:
                sysregs[name] = "NOT_IN_XML"
                continue
            num, bits = reg_by_name[name]
            try:
                raw = g.rsp(f"p{num:x}", expect_ok=False)
                sysregs[name] = {
                    "regnum": num, "bits": bits, "raw": raw,
                    "value": f"0x{int.from_bytes(bytes.fromhex(raw), 'little'):x}",
                }
            except Exception as exc:
                sysregs[name] = "ERROR " + repr(exc)
        hmp["sysregs"] = sysregs

        # Walk TTBR0 live tables for each target VA.
        page_walk = {}
        try:
            def sysval(name):
                item = sysregs.get(name)
                if not isinstance(item, dict):
                    raise RuntimeError(f"{name} unavailable")
                return int(item["value"], 16)
            tcr = sysval("TCR_EL1")
            ttbr0 = sysval("TTBR0_EL1")
            mair = sysval("MAIR_EL1")
            t0sz = tcr & 0x3F
            tg0 = (tcr >> 14) & 3
            levels = (60 - t0sz) // 9
            start_level = 4 - levels
            if tg0 != 0:
                raise RuntimeError(f"TG0={tg0}, not 4KB granule")
            table = ttbr0 & 0x0000FFFFFFFFF000
            for va in tests:
                cur_table = table
                found = None
                for level in range(start_level, 4):
                    shift = 12 + 9 * (3 - level)
                    idx = (va >> shift) & 0x1FF
                    desc_pa = cur_table + idx * 8
                    desc = int.from_bytes(g.read_bytes(desc_pa, 8), "little")
                    if (desc & 3) == 0:
                        found = {"error": "invalid descriptor", "level": level, "desc_pa": f"0x{desc_pa:x}"}
                        break
                    if (desc & 3) == 3:
                        if level == 3:
                            page_size = 1 << 12
                            pa = (desc & 0x0000FFFFFFFFF000) | (va & 0xFFF)
                        else:
                            cur_table = desc & 0x0000FFFFFFFFF000
                            continue
                    elif (desc & 3) == 1 and level < 3:
                        page_size = 1 << shift
                        pa = ((desc & 0x0000FFFFFFFFF000) & ~((1 << shift) - 1)) | (va & ((1 << shift) - 1))
                    else:
                        found = {"error": "invalid block/page descriptor", "level": level, "desc_pa": f"0x{desc_pa:x}"}
                        break
                    ap = (desc >> 6) & 3
                    attr = (desc >> 2) & 7
                    found = {
                        "level": level,
                        "page_size": page_size,
                        "desc_pa": f"0x{desc_pa:x}",
                        "desc": f"0x{desc:x}",
                        "pa": f"0x{pa:x}",
                        "ap": ap,
                        "ap_rw": (ap & 2) == 0,
                        "pxn": (desc >> 53) & 1,
                        "uxn": (desc >> 54) & 1,
                        "af": (desc >> 10) & 1,
                        "sh": (desc >> 8) & 3,
                        "attr_idx": attr,
                        "mair_attr": (mair >> (8 * attr)) & 0xFF,
                    }
                    break
                page_walk[f"0x{va:x}"] = found
        except Exception as exc:
            page_walk["error"] = repr(exc)
        hmp["page_walk"] = page_walk
        # GDB virtual-memory read/write-read-restore probe.
        try:
            g.rsp("Hg0")
            for addr in tests:
                before_raw = g.rsp(f"m{addr:x},4", expect_ok=False)
                gdb[f"0x{addr:x}"] = {"before_raw": before_raw}
                try:
                    before = bytes.fromhex(before_raw)
                    g.rsp(f"M{addr:x},4:{(0x5A17C0DE).to_bytes(4, 'little').hex()}")
                    after_raw = g.rsp(f"m{addr:x},4", expect_ok=False)
                    g.rsp(f"M{addr:x},4:{before.hex()}")
                    restored_raw = g.rsp(f"m{addr:x},4", expect_ok=False)
                    gdb[f"0x{addr:x}"].update({
                        "before_hex": before.hex(),
                        "after_raw": after_raw,
                        "after_hex": bytes.fromhex(after_raw).hex(),
                        "restored_raw": restored_raw,
                        "restored_hex": bytes.fromhex(restored_raw).hex(),
                        "rw": bytes.fromhex(after_raw) == (0x5A17C0DE).to_bytes(4, "little"),
                    })
                except Exception as exc:
                    gdb[f"0x{addr:x}"]["error"] = repr(exc)
        except Exception as exc:
            gdb["error"] = repr(exc)
        report = {
            "schema": "z8-live-af-stage3b-alias-probe/v1",
            "package": str(args.package),
            "package_sha256": hashlib.sha256(args.package.read_bytes()).hexdigest(),
            "extended_loader": args.extend,
            "loader_end": "0x40BD5000" if args.extend else "0x40BB9000",
            "hmp": hmp,
            "gdb": gdb,
            "tmp_main_removed": False,
        }
        (out / "mmu-probe.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    try:
        tmp.unlink()
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    main()
