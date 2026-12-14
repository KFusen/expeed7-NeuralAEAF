#!/usr/bin/env python3
"""Exact dynamic guest-instruction counter for one Z8AI inference.

Run inside WSL (qemu-aarch64 available):
  python3 nb_insncount.py --binary build/nb_bench_aarch64 --model z8_nanobird.z8ai --out eval/insn.json

``qemu-aarch64 -d nochain,in_asm,exec`` logs each translated block once and one
Trace line per execution; summing block instruction counts weighted by
executions gives exact retired guest instructions.  Measuring reps=1 and reps=0
and subtracting removes process startup.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess

BLOCK_RE = re.compile(r"^0x([0-9a-fA-F]+):\s*$")
OBJD_RE = re.compile(r"^OBJD-T: ([0-9a-fA-F]+)$")
TRACE_RE = re.compile(r"^Trace \d+: 0x[0-9a-fA-F]+ \[[0-9a-fA-F]+/([0-9a-fA-F]+)/")


def trace_counts(binary: str, model: str, which: int, reps: int, log: pathlib.Path) -> dict:
    if log.exists():
        log.unlink()
    subprocess.run(
        ["qemu-aarch64", "-d", "nochain,in_asm,exec", "-D", str(log),
         binary, model, str(which), str(reps)],
        check=True, stdout=subprocess.DEVNULL,
    )
    sizes: dict[int, int] = {}
    counts: dict[int, int] = {}
    cur = None
    with log.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = TRACE_RE.match(line)
            if m is not None:
                pc = int(m.group(1), 16)
                counts[pc] = counts.get(pc, 0) + 1
                continue
            m = BLOCK_RE.match(line)
            if m is not None:
                cur = int(m.group(1), 16)
                sizes.setdefault(cur, 0)
                continue
            m = OBJD_RE.match(line)
            if m is not None and cur is not None:
                sizes[cur] += len(m.group(1)) // 8
                continue
    total = 0
    missing = 0
    for pc, n in counts.items():
        if pc in sizes:
            total += sizes[pc] * n
        else:
            missing += 1
    log.unlink()
    return {"instructions": total, "blocks": len(sizes),
            "executions": sum(counts.values()), "unresolved_blocks": missing}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", default="/tmp")
    args = ap.parse_args()

    work = pathlib.Path(args.workdir)
    result = {"method": "qemu-aarch64 -d nochain,in_asm,exec, reps1 - reps0",
              "model": args.model}
    for name, which in (("scalar", 0), ("neon", 1)):
        base = trace_counts(args.binary, args.model, which, 0, work / f"insn_{name}_0.log")
        one = trace_counts(args.binary, args.model, which, 1, work / f"insn_{name}_1.log")
        result[name] = {
            "baseline_reps0": base["instructions"],
            "reps1": one["instructions"],
            "per_inference": one["instructions"] - base["instructions"],
            "blocks": one["blocks"],
            "executions": one["executions"],
            "unresolved_blocks": one["unresolved_blocks"],
        }
    s = result["scalar"]["per_inference"]
    n = result["neon"]["per_inference"]
    result["speedup_instructions_scalar_over_neon"] = round(s / n, 3) if n else None
    result["reduction_percent"] = round(100.0 * (1.0 - n / s), 2) if s else None
    pathlib.Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
