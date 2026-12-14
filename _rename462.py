#!/usr/bin/env python3
"""Rename the clean 04.61.00 clone to the 04.62.00 working tree."""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent
TEXT_SUFFIXES = {".py", ".sh", ".c", ".h", ".S", ".ld", ".md", ".json",
                 ".txt", ".csv"}
REPL = [
    ("stage_rel0461_p1", "stage_rel0462_p1"),
    ("build_rel0461_p1", "build_rel0462_p1"),
    ("dist-probe-0461-p1", "dist-probe-0462-p1"),
    ("rel_0461_p1", "rel_0462_p1"),
    ("Z_8_0461.bin", "Z_8_0462.bin"),
    ("eg2070_046100.bi", "eg2070_046200.bi"),
    ("eg2070_0461r1.bi", "eg2070_0462r1.bi"),
    ("04.61.00", "04.62.00"),
    ("04.61", "04.62"),
    ("C 4.61", "C 4.62"),
    ("4.61", "4.62"),
    ("REL0461", "REL0462"),
    ("R0461", "R0462"),
    ("rel0461", "rel0462"),
    ("046100", "046200"),
    ("0461", "0462"),
    ("0x30302E31362E3430", "0x30302E32362E3430"),
    # 0xEB2A04 public display word: mov w9,#0x31 -> mov w9,#0x32.
    ("0x52800629", "0x52800649"),
    ("mov w9, #0x31", "mov w9, #0x32"),
]


def main() -> int:
    changed = 0
    renamed = 0
    for p in sorted(ROOT.rglob("*"), key=lambda q: len(q.parts),
                    reverse=True):
        if not p.exists():
            continue
        if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES:
            if p.name == "_rename462.py":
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
