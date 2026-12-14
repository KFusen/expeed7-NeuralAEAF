#!/usr/bin/env python3
"""Rename the clean 04.63.00 clone to the isolated 04.64.00 NP2K tree."""
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parent
TEXT_SUFFIXES = {".py", ".sh", ".c", ".h", ".S", ".ld", ".md", ".json",
                 ".txt", ".csv"}
REPL = [
    ("stage_rel0463_p1", "stage_rel0464_np2k"),
    ("build_rel0463_p1", "build_rel0464_np2k"),
    ("dist-probe-0463-p1", "dist-probe-0464-np2k"),
    ("rel_0463_p1", "rel_0464_np2k"),
    ("Z_8_0463.bin", "Z_8_0464.bin"),
    ("eg2070_046300.bi", "eg2070_046400.bi"),
    ("eg2070_0463r1.bi", "eg2070_0464r1.bi"),
    ("04.63.00", "04.64.00"),
    ("04.63", "04.64"),
    ("4.63", "4.64"),
    ("REL0463", "REL0464"),
    ("R0463", "R0464"),
    ("rel0463", "rel0464"),
    ("046300", "046400"),
    ("0463", "0464"),
    # 04.64.00 identity u64 little-endian "04.64.00".
    ("0x30302E33362E3430", "0x30302E34362E3430"),
    # 0xEB2A04 public display word: mov w9,#0x33 -> mov w9,#0x34.
    ("0x52800669", "0x52800689"),
    ("mov w9, #0x33", "mov w9, #0x34"),
]


def main() -> int:
    for stale in ("build_rel0463_p1", "build6f"):
        p = ROOT / stale
        if p.exists():
            shutil.rmtree(p)
    changed = 0
    renamed = 0
    for p in sorted(ROOT.rglob("*"), key=lambda q: len(q.parts),
                    reverse=True):
        if not p.exists():
            continue
        if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES:
            if p.name.startswith("_rename"):
                continue
            try:
                text = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                text = None
            if text is not None:
                new = text
                for old, rep in REPL:
                    new = new.replace(old, rep)
                if new != text:
                    p.write_text(new, encoding="utf-8", newline="")
                    changed += 1
        name = p.name
        if name.startswith("_rename"):
            continue
        newname = name
        for old, rep in REPL:
            newname = newname.replace(old, rep)
        if newname != name:
            p.rename(p.with_name(newname))
            renamed += 1
    print(f"renamed {changed} text files, {renamed} paths")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
