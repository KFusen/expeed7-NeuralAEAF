#!/usr/bin/env python3
"""Rename the clean 04.62.00 clone to the 04.63.00 working tree."""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent
TEXT_SUFFIXES = {".py", ".sh", ".c", ".h", ".S", ".ld", ".md", ".json",
                 ".txt", ".csv"}
REPL = [
    ("stage_rel0462_p1", "stage_rel0463_p1"),
    ("build_rel0462_p1", "build_rel0463_p1"),
    ("dist-probe-0462-p1", "dist-probe-0463-p1"),
    ("rel_0462_p1", "rel_0463_p1"),
    ("Z_8_0462.bin", "Z_8_0463.bin"),
    ("eg2070_046200.bi", "eg2070_046300.bi"),
    ("eg2070_0462r1.bi", "eg2070_0463r1.bi"),
    ("04.62.00", "04.63.00"),
    ("04.62", "04.63"),
    ("C 4.62", "C 4.63"),
    ("4.62", "4.63"),
    ("REL0462", "REL0463"),
    ("R0462", "R0463"),
    ("rel0462", "rel0463"),
    ("046200", "046300"),
    ("0462", "0463"),
    # 04.63.00 identity u64 little-endian "04.63.00".
    ("0x30302E32362E3430", "0x30302E33362E3430"),
    # 0xEB2A04 public display word: mov w9,#0x32 -> mov w9,#0x33.
    ("0x52800649", "0x52800669"),
    ("mov w9, #0x32", "mov w9, #0x33"),
]


def main() -> int:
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
