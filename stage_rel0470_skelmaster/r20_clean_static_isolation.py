#!/usr/bin/env python3
"""04.54.01 static CPU1/CPU2 buffer-isolation audit.

Hard invariant: CPU1's z8p_af_r20_step() may use ONLY the CPU1-exclusive
Z8P_DMA_VA / Z8P_SCRATCH_VA windows.  CPU2 (af_veto_task) owns
c->veto_scratch_ptr and c->veto_rgb_ptr.  This audit extracts the exact
function body and rejects any reference to either CPU2 pointer, to c->af.veto*
state, or to any translation probe (AT S1E1R / PAR_EL1).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE / "src" / "z8_probe_af.c"


def function_body(text: str, name: str) -> str:
    m = re.search(r"\bint\s+" + re.escape(name) + r"\s*\([^)]*\)\s*\{", text)
    if m is None:
        raise RuntimeError(f"{name} definition not found")
    start = m.end() - 1
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    raise RuntimeError(f"{name} body is not closed")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=pathlib.Path,
                    default=HERE / "r20_clean_static_isolation.json")
    args = ap.parse_args()
    text = SRC.read_text(encoding="utf-8")
    body = function_body(text, "z8p_af_r20_step")
    # Comments explain the contract; only executable tokens count.
    code = re.sub(r"/\*.*?\*/", "", body, flags=re.S)
    code = re.sub(r"//[^\n]*", "", code)
    forbidden = {
        "veto_rgb_ptr": "veto_rgb_ptr" in code,
        "veto_scratch_ptr": "veto_scratch_ptr" in code,
        "af_veto_state": bool(re.search(r"af\s*\.\s*veto", code)),
        "at_s1e1r": "at s1e1r" in code.lower(),
        "par_el1": "par_el1" in code.lower(),
    }
    # The whole release source must stay free of the real-silicon killers.
    full_lower = text.lower()
    global_forbidden = {
        "at_s1e1r_source": "at s1e1r" in full_lower,
        "par_el1_source": "par_el1" in full_lower,
        "null_0x90": "0x90" in code and "null" in code.lower(),
    }
    checks = {
        "status": "PASS",
        "function": "z8p_af_r20_step",
        "function_body_bytes": len(body),
        "cpu1_scratch_alias_only": ("z8p_get_scratch()" in code and
                                    "z8p_get_dma()" in code),
        "forbidden_in_function": forbidden,
        "forbidden_in_source": global_forbidden,
    }
    ok = (not any(forbidden.values()) and
          not any(global_forbidden.values()) and
          checks["cpu1_scratch_alias_only"])
    checks["status"] = "PASS" if ok else "FAIL"
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print(f"R20 static isolation {checks['status']}: "
          f"forbidden={ {k: v for k, v in forbidden.items() if v} } "
          f"source={ {k: v for k, v in global_forbidden.items() if v} }")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
