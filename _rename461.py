#!/usr/bin/env python3
"""Rename the clean 04.60.00 clone to the 04.62.00 working tree."""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent
TEXT_SUFFIXES = {".py", ".sh", ".c", ".h", ".S", ".ld", ".md", ".json",
                 ".txt", ".csv"}
REPL = [
    ("stage_rel0460_p1", "stage_rel0462_p1"),
    ("build_rel0460_p1", "build_rel0462_p1"),
    ("dist-probe-0460-p1", "dist-probe-0462-p1"),
    ("rel_0460_p1", "rel_0462_p1"),
    ("Z_8_0460.bin", "Z_8_0462.bin"),
    ("eg2070_046000.bi", "eg2070_046200.bi"),
    ("eg2070_0460r1.bi", "eg2070_0462r1.bi"),
    ("04.60.00", "04.62.00"),
    ("04.60", "04.62"),
    ("C 4.60", "C 4.62"),
    ("4.60", "4.62"),
    ("REL0460", "REL0462"),
    ("R0460", "R0462"),
    ("rel0460", "rel0462"),
    ("046000", "046200"),
    ("0460", "0462"),
    ("0x30302E30362E3430", "0x30302E32362E3430"),
    # 0xEB2A04 public display word: mov w9,#0x30 -> mov w9,#0x31.
    ("0x52800609", "0x52800649"),
    ("mov w9, #0x30", "mov w9, #0x32"),
]


def main() -> int:
    changed = 0
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in TEXT_SUFFIXES:
            continue
        if p.name == "_rename461.py":
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        new = text
        for old, rep in REPL:
            new = new.replace(old, rep)
        if new != text:
            p.write_text(new, encoding="utf-8", newline="")
            changed += 1
    print(f"renamed {changed} text files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
