#!/usr/bin/env python3
"""Phase R19 strict audit.

R16 keeps the whole-image 0-SIMD/0-FP guarantee everywhere EXCEPT the single
Bird-Slim worker translation unit:

  * every non-worker object (z8_probe*.o, z8_probe_hooks.o) must contain
    ZERO Advanced SIMD and ZERO scalar FP instructions;
  * every hook trampoline must be pure GPR;
  * z8ai_infer_neon.o is the ONLY object allowed to contain SIMD.  It must
    contain ZERO scalar FP, ZERO sdot/udot (ARMv8.0 only), ZERO MMIO and no
    PMCR/PMCCNTR access, and it must actually use integer NEON
    (smull/smlal/sadalp/saddw family);
  * a static call-graph walk from every hook trampoline must prove that no
    trampoline can reach ANY z8ai_* symbol.  The only direct callers of
    z8ai_infer_guarded() must be the CPU1 Slim worker path (and the CPU2/CPU0
    worker-path entry points), never a hot hook.

Usage:
    python3 r20_clean/r20_clean_asm_audit.py --objdir build_rel0453 \
        --bin build_rel0453/z8_probe_linked.bin --json build_rel0453/r20_clean_asm_audit.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys

OBJDUMP = "aarch64-linux-gnu-objdump"
NM = "aarch64-linux-gnu-nm"
OBJCOPY = "aarch64-linux-gnu-objcopy"
HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE / "src"

FP_SCALAR = {
    "fabs", "fadd", "faddp", "fccmp", "fccmpe", "fcmeq", "fcmge", "fcmgt",
    "fcmle", "fcmlt", "fcmne", "fcmpe", "fcmp", "fcvt", "fcvtas", "fcvtau",
    "fcvtms", "fcvtmu", "fcvtn", "fcvtnu", "fcvtps", "fcvtpu", "fcvtxn",
    "fcvtzs", "fcvtzu", "fdiv", "fjcvtzs", "fmadd", "fmax", "fmaxnm",
    "fmin", "fminnm", "fmla", "fmls", "fmov", "fmsub", "fmul", "fmulx",
    "fneg", "fnmadd", "fnmsub", "fnmul", "frecpe", "frecps", "frecpx",
    "frinta", "frinti", "frintm", "frintn", "frintp", "frintx", "frintz",
    "frsqrte", "frsqrts", "fsqrt", "fsub", "scvtf", "ucvtf",
}
NEON = {
    "addv", "addp", "bif", "bit", "bsl", "cnt", "dup", "ext", "fmlal",
    "fmlsl", "ins", "ld1", "ld2", "ld3", "ld4", "movi", "mvni", "rev16",
    "rev32", "rev64", "saba", "sabal", "sabd", "sabdl", "sadalp", "saddl",
    "saddlp", "saddlv", "saddw", "shadd", "shl", "shll", "shrn", "shsub",
    "sli", "smax", "smaxp", "smaxv", "smin", "sminp", "sminv", "smlal",
    "smlal2", "smlsl", "smlsl2", "smov", "smull2", "sqadd", "sqdmlal",
    "sqdmlsl", "sqdmulh", "sqdmull", "sqneg", "sqrdmulh", "sqrshl",
    "sqshl", "sqsub", "srhadd", "sri", "srshl", "srshr", "srsra", "sshll",
    "sshll2", "sshr", "ssra", "ssubl", "ssubw", "st1", "st2", "st3", "st4",
    "sxtl", "sxtl2", "tbl", "tbx", "trn1", "trn2", "uaba", "uabal", "uabd",
    "uabdl", "uadalp", "uaddl", "uaddlp", "uaddlv", "uaddw", "ucvtf",
    "uhadd", "uhsub", "umax", "umaxp", "umaxv", "umin", "uminp", "uminv",
    "umlal", "umlal2", "umlsl", "umlsl2", "umov", "umull2", "uqadd",
    "uqdmlal", "uqdmlsl", "uqdmulh", "uqdmull", "uqneg", "uqrdmulh",
    "uqrshl", "uqshl", "uqsub", "urhadd", "urshl", "urshr", "ursra",
    "ushll", "ushll2", "ushr", "usra", "usubl", "usubw", "uzp1", "uzp2",
    "xtn", "xtn2", "zip1", "zip2", "sdot", "udot",
}
LINE_RE = re.compile(r"^\s*([0-9a-f]+):\s+([0-9a-f ]+?)\s+(.*)$")
SIMD_OPERAND_RE = re.compile(
    r"(?:^|[,\s\[\]!])(?:v[0-9]+(?:\.[0-9]+[bhsdq])?"
    r"|[sdhq][0-9]+)(?=$|[,\s\]!])")
COMMENT_RE = re.compile(r"\s*(?://|;).*$")
BRANCHES = ("b", "bl", "br", "blr", "ret", "cbz", "cbnz", "tbz", "tbnz")
FUNC_RE = re.compile(r"^([0-9a-f]+) <([^>]+)>:$")
CALL_RE = re.compile(r"\b(?:bl|b)\s+([0-9a-f]+)\s+<([^>]+)>")

NON_WORKER_OBJECTS = (
    "z8_probe.o", "z8_probe_crop.o", "z8_probe_af.o", "z8_probe_l2af.o",
    "z8_probe_b2p.o", "z8_probe_r19.o", "z8_probe_r19_animal.o",
    "z8_probe_r20.o", "z8_probe_static_af.o", "z8_probe_rev.o",
    "z8_probe_np2k.o", "z8_probe_npd.o", "z8_probe_s1.o",
    "z8_probe_hooks.o",
)
# 05.29.00: Hook #4 / #9 are retired; z8_probe_static_af.o / z8_probe_rev.o are
# still compiled for host tests but --gc-sections drops them from the blob, so
# a missing object is not a failure (when present they are still audited).
OPTIONAL_OBJECTS = ("z8_probe_static_af.o", "z8_probe_rev.o")
HOOK_SYMBOLS = (
    "z8_probe_result_trampoline", "z8_probe_publish_trampoline",
    "z8_probe_spawn_trampoline", "z8_probe_s1_trampoline",
    "z8_probe_mode_tap_trampoline", "z8_probe_cand_tap_trampoline",
    "z8_probe_r19_vote_trampoline", "z8_probe_r19_err_trampoline",
    "z8_probe_h1_trampoline", "z8_probe_h2_trampoline",
    "z8_probe_h3_trampoline", "z8_probe_s2_trampoline",
    "z8_probe_npd_trampoline",
    "z8_probe_servo_op3_trampoline",
    "z8_probe_servo_op3_e530_trampoline",
)
RETIRED = (
    "z8_probe_gui_theme_trampoline", "fw_gui_theme_resume",
    "z8p_r7_palette_tick", "z8p_r7_palette_sync",
    "af_pal_rd", "af_pal_wr", "z8_probe_theme_color_trampoline",
    "z8p_r12_layer1_hook", "z8p_r12_layer1_hook_full",
    "z8_probe_afbox_trampoline", "z8_probe_r15_err_trampoline",
    "z8_probe_r15_grid_trampoline", "z8p_r14_gv_recolor",
    "z8p_r15_err_filter", "z8p_r15_grid_tap",
    "z8_probe_deadband_trampoline", "fw_deadband_resume",
)
INT_NEON_OPS = ("smull", "smull2", "smlal", "smlal2", "sadalp", "saddw",
                "saddl", "sabd", "sabal", "smax", "smin")


def run(cmd):
    out = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)} failed: {out.stderr.strip()}")
    return out.stdout


def objdump(path, symbol=None):
    cmd = [OBJDUMP, "-d"]
    if symbol is not None:
        cmd.append(f"--disassemble={symbol}")
    cmd.append(str(path))
    return run(cmd)


def symbol_ranges(elf):
    """name -> (va, size) for every defined text function."""
    out = run([NM, "--print-size", "--defined-only", str(elf)])
    syms = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        va, size, typ, name = parts
        if typ.lower() not in ("t", "w"):
            continue
        syms[name] = (int(va, 16), int(size, 16))
    return syms


def is_fp_mnemonic(base: str) -> bool:
    # Every AArch64 mnemonic beginning with 'f' is scalar/vector FP
    # (fadd/fmul/fsub/fdiv/fmov/fmla/fcvtzs...), plus the scvtf/ucvtf family.
    return base in FP_SCALAR or base.startswith("f")


def audit_text(text, allow_simd=False):
    bad = []
    instructions = 0
    lines = []
    for line in text.splitlines():
        m = LINE_RE.match(line)
        if not m:
            continue
        rest = COMMENT_RE.sub("", m.group(3).strip())
        if not rest:
            continue
        parts = rest.split(None, 1)
        mnemonic = parts[0].lower()
        operands = parts[1] if len(parts) > 1 else ""
        base = mnemonic.split(".")[0]
        instructions += 1
        lines.append(" ".join(rest.split()))
        reason = None
        if base.startswith("v"):
            reason = "vector mnemonic"
        elif is_fp_mnemonic(base):
            reason = "scalar FP mnemonic"
        elif base in NEON and not allow_simd:
            reason = "Advanced SIMD mnemonic"
        elif (base not in BRANCHES and
              SIMD_OPERAND_RE.search(operands) and not allow_simd):
            reason = "SIMD/FP register operand"
        elif re.search(r"\b(?:fpcr|fpsr)\b", operands):
            reason = "FP system register"
        if reason is not None:
            bad.append({"insn": rest, "reason": reason})
    return instructions, bad, lines


def audit_npd_trampoline_line(rest: str):
    """Return None if an instruction is legal inside z8_probe_npd_trampoline.

    04.85.00 allows ONLY:
      * GPR x0..x7/x30/fpsr/fpcr save/restore and stock call/tail-branch;
      * stp/ldp qA, qB, [sp, #imm] for the 32 full 128-bit NEON registers.
    Any vector arithmetic / FP mnemonic / other vector operand is rejected.
    """
    parts = rest.split(None, 1)
    base = parts[0].lower().split(".")[0]
    operands = parts[1].strip() if len(parts) > 1 else ""
    if re.search(r"\b(?:fpcr|fpsr)\b", operands):
        if base in ("mrs", "msr") and re.match(
                r"^x(?:[0-9]|[12][0-9]|30),\s*(?:fpsr|fpcr)$|"
                r"^(?:fpsr|fpcr),\s*x(?:[0-9]|[12][0-9]|30)$", operands):
            return None
        return "FP system register outside fpsr/fpcr save/restore"
    if base in ("stp", "ldp") and re.match(
            r"^q(?:[0-9]|[12][0-9]|3[01]),\s*q(?:[0-9]|[12][0-9]|3[01]),\s*"
            r"\[sp(?:,\s*#(?:0x[0-9a-f]+|[0-9]+))?\]$", operands):
        return None
    if is_fp_mnemonic(base):
        return "FP mnemonic in Hook #14 trampoline"
    if base in NEON or SIMD_OPERAND_RE.search(operands):
        return "SIMD operand outside q save/restore"
    return None


def audit_npd_trampoline_lines(lines):
    bad = []
    for ln in lines:
        reason = audit_npd_trampoline_line(ln)
        if reason is not None:
            bad.append({"insn": ln, "reason": reason})
    return bad


def audit_neon_worker(text):
    """Worker-only audit: integer SIMD allowed, FP / sdot / udot forbidden."""
    fp = []
    dot = []
    int_ops = set()
    mmio = []
    pmu = []
    instructions = 0
    lines = []
    for line in text.splitlines():
        m = LINE_RE.match(line)
        if not m:
            continue
        rest = COMMENT_RE.sub("", m.group(3).strip())
        if not rest:
            continue
        instructions += 1
        lines.append(" ".join(rest.split()))
        parts = rest.split(None, 1)
        base = parts[0].lower().split(".")[0]
        operands = parts[1] if len(parts) > 1 else ""
        if is_fp_mnemonic(base) or re.search(r"\b(?:fpcr|fpsr)\b", operands):
            fp.append(rest)
        if base in ("sdot", "udot"):
            dot.append(rest)
        if base in INT_NEON_OPS:
            int_ops.add(base)
        src = re.sub(r"<[^>]*>", "", rest)
        if re.search(r"0x15c8|0x1548", src, re.IGNORECASE):
            mmio.append(rest)
        if re.search(r"\b(?:pmcr|pmccntr|pmovsclr|pmselr|pmxevcntr)_el0\b",
                     operands, re.IGNORECASE):
            pmu.append(rest)
    # no FDIV/FSQRT/FCVT style mnemonics can hide behind a different prefix
    return {
        "instructions": instructions,
        "fp": fp,
        "sdot_udot": dot,
        "mmio": mmio,
        "pmu": pmu,
        "integer_neon_ops": sorted(int_ops),
        "lines": lines,
    }


def audit_division(text):
    """Return every sdiv/udiv instruction in a disassembly (R19 Hook #7 gate)."""
    hits = []
    for line in text.splitlines():
        m = LINE_RE.match(line)
        if not m:
            continue
        rest = COMMENT_RE.sub("", m.group(3).strip())
        if not rest:
            continue
        base = rest.split(None, 1)[0].lower().split(".")[0]
        if base in ("sdiv", "udiv"):
            hits.append(" ".join(rest.split()))
    return hits


def _edge_graph(disasm, ranges):
    """Build name -> set(names) from direct bl/b relocations in an ELF dump."""
    graph = {}
    cur = None
    for line in disasm.splitlines():
        fm = FUNC_RE.match(line.strip())
        if fm:
            cur = fm.group(2)
            graph.setdefault(cur, set())
            continue
        if cur is None:
            continue
        for m in CALL_RE.finditer(line):
            target = m.group(2)
            # objdump prints the resolved local/global symbol name
            graph.setdefault(cur, set()).add(target)
    return graph


def reachable(graph, start):
    seen = set()
    stack = [start]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        stack.extend(graph.get(n, ()))
    return seen


def hook6(lines):
    body = "\n".join(lines)
    return {
        "cand26_arg": bool(re.search(r"ldr x3, \[sp, #(?:0x178|376)\]", body)),
        "pool_arg": bool(re.search(r"ldr x4, \[sp, #(?:0x0?8|8)\]", body)),
        "calls_tap": bool(re.search(r"bl .*z8p_b2_cand_tap", body)),
        "no_mode2_gate": re.search(r"cmp w20, #0x2", body) is None,
        "replays_mov": bool(re.search(r"mov w8, #0x1b28", body)),
        "resume": bool(re.search(r"b 410f2f3c", body)),
    }


def hook_s2(lines):
    body = "\n".join(lines)
    return {
        "frame_0x100": bool(re.search(r"sub\s+sp,\s*sp,\s*#0x100", body)),
        "calls_should_skip": "z8p_s2_should_skip" in body,
        "saved_x0_zero": bool(re.search(
            r"str\s+[wx]zr,\s*\[sp(?:,\s*#0x0*0)?\]", body)),
        "returns_directly": bool(re.search(r"\bret\b", body)),
        "tail_s2_orig_40fe6df0": bool(re.search(r"b\s+40fe6df0", body)),
    }


def _q_pairs(lines, op):
    """Sorted list of (reg_a, reg_b, offset) for stp/ldp q pairs."""
    out = []
    for ln in lines:
        m = re.match(
            rf"^{op}\s+q(\d+),\s*q(\d+),\s*\[sp(?:,\s*#(0x[0-9a-f]+|[0-9]+))?\]$",
            ln)
        if m:
            off = int(m.group(3), 0) if m.group(3) else 0
            out.append((int(m.group(1)), int(m.group(2)), off))
    return out


def hook_npd(lines):
    body = "\n".join(lines)
    qs = _q_pairs(lines, "stp")
    ql = _q_pairs(lines, "ldp")
    qs_regs = sorted(r for a, b, _o in qs for r in (a, b))
    ql_regs = sorted(r for a, b, _o in ql for r in (a, b))
    fp = "\n".join(lines)
    return {
        "frame_0x260": bool(re.search(
            r"sub\s+sp,\s*sp,\s*#(?:0x260|608)", body)),
        "saves_x0_x1": bool(re.search(r"stp\s+x0,\s*x1,\s*\[sp", body)),
        "saves_x2_x3": bool(re.search(r"stp\s+x2,\s*x3,\s*\[sp", body)),
        "saves_x4_x5": bool(re.search(r"stp\s+x4,\s*x5,\s*\[sp", body)),
        "saves_x6_x7": bool(re.search(r"stp\s+x6,\s*x7,\s*\[sp", body)),
        "saves_x30_sp40": bool(re.search(
            r"str\s+x30,\s*\[sp,\s*#(?:0x40|64)\]", body)),
        "saves_fpsr_sp48": bool(re.search(
            r"mrs\s+x30,\s*fpsr", fp) and
            re.search(r"str\s+x30,\s*\[sp,\s*#(?:0x48|72)\]", body)),
        "saves_fpcr_sp50": bool(re.search(
            r"mrs\s+x30,\s*fpcr", fp) and
            re.search(r"str\s+x30,\s*\[sp,\s*#(?:0x50|80)\]", body)),
        "saves_all_q0_q31": len(qs) == 16 and qs_regs == list(range(32)),
        "arg_ctx_x19": bool(re.search(r"mov\s+x0,\s*x19", body)),
        "calls_on_grid_done": bool(re.search(
            r"bl\s+.*z8p_npd_on_grid_done", body)),
        "restores_x0_x1": bool(re.search(r"ldp\s+x0,\s*x1,\s*\[sp", body)),
        "restores_x6_x7": bool(re.search(r"ldp\s+x6,\s*x7,\s*\[sp", body)),
        "restores_x30_sp40": bool(re.search(
            r"ldr\s+x30,\s*\[sp,\s*#(?:0x40|64)\]", body)),
        "restores_fpsr_sp48": bool(re.search(
            r"ldr\s+x30,\s*\[sp,\s*#(?:0x48|72)\]", body) and
            re.search(r"msr\s+fpsr,\s*x30", fp)),
        "restores_fpcr_sp50": bool(re.search(
            r"ldr\s+x30,\s*\[sp,\s*#(?:0x50|80)\]", body) and
            re.search(r"msr\s+fpcr,\s*x30", fp)),
        "restores_all_q0_q31": len(ql) == 16 and ql_regs == list(range(32)),
        "restores_sp_0x260": bool(re.search(
            r"add\s+sp,\s*sp,\s*#(?:0x260|608)", body)),
        "tail_stock_40d2d664": bool(re.search(r"b\s+40d2d664", body)),
    }


def _stack_frame_size(text, func):
    """Conservative stack-frame upper bound from disassembly (bytes).

    GCC may emit a named function plus `.constprop.N` / `.isra.N` clones;
    every block whose name is `func` or starts with `func + "."` is part of
    the same logical function.  A missing or completely empty match returns
    -1 so structural checks fail instead of silently reporting 0.
    """
    blocks = _function_blocks(text)
    names = [n for n in blocks
             if n == func or n.startswith(func + ".")]
    if not names:
        return -1
    max_sp = 0
    saw_insn = False
    for name in names:
        lines = blocks[name]
        sp = 0
        for line in lines:
            m = LINE_RE.match(line)
            if not m:
                continue
            rest = COMMENT_RE.sub("", m.group(3).strip())
            if not rest:
                continue
            saw_insn = True
            parts = rest.split(None, 1)
            base = parts[0].lower().split(".")[0]
            ops = parts[1] if len(parts) > 1 else ""
            mm = re.match(
                r"^sp,\s*sp,\s*#(0x[0-9a-f]+|[0-9]+)"
                r"(?:,\s*lsl\s*#(0x[0-9a-f]+|[0-9]+))?$", ops)
            if base in ("sub", "add") and mm:
                imm = int(mm.group(1), 0)
                shift = int(mm.group(2), 0) if mm.group(2) else 0
                imm <<= shift
                sp = sp + imm if base == "sub" else sp - imm
                if sp > max_sp:
                    max_sp = sp
                continue
            mm2 = re.search(
                r"\[sp,\s*#(-(?:0x[0-9a-f]+|[0-9]+))\]!", ops)
            if base in ("stp", "str", "stur", "std") and mm2:
                imm = abs(int(mm2.group(1), 0))
                sp += imm
                if sp > max_sp:
                    max_sp = sp
    return max_sp if saw_insn else -1


def _function_blocks(disasm):
    blocks = {}
    cur = None
    for line in disasm.splitlines():
        fm = FUNC_RE.match(line.strip())
        if fm:
            cur = fm.group(2)
            blocks.setdefault(cur, [])
            continue
        if cur is not None:
            blocks[cur].append(line)
    return blocks


def hook_npd_no_nikon(disasm, graph, probe_lo, probe_hi):
    """Hook #14 C body must never call a Nikon address outside the cave."""
    blocks = _function_blocks(disasm)
    reach = reachable(graph, "z8p_npd_on_grid_done")
    bad = []
    for name in sorted(reach):
        for line in blocks.get(name, []):
            m = LINE_RE.match(line)
            if not m:
                continue
            rest = COMMENT_RE.sub("", m.group(3).strip())
            if not rest:
                continue
            parts = rest.split(None, 1)
            mnemonic = parts[0].lower().split(".")[0]
            operands = parts[1] if len(parts) > 1 else ""
            if mnemonic == "blr":
                bad.append({"function": name, "insn": rest,
                            "reason": "indirect call"})
                continue
            if mnemonic not in ("bl", "b"):
                continue
            tm = re.match(r"(?:#)?(?:0x)?([0-9a-f]+)\b", operands.strip())
            if not tm:
                continue
            target = int(tm.group(1), 16)
            if target < probe_lo or target >= probe_hi:
                bad.append({"function": name, "insn": rest,
                            "reason": "branch/call outside probe cave"})
    return reach, bad


def hook_vote(lines):
    body = "\n".join(lines)
    return {
        "frame_0x100": bool(re.search(r"sub\s+sp,\s*sp,\s*#0x100", body)),
        "calls_sort_first": bool(re.search(r"bl\s+40e0dbe8", body)),
        "calls_vote": bool(re.search(r"bl .*z8p_r19_grid_vote", body)),
        "arg_n_from_entry_x0": bool(re.search(
            r"ldr\s+w0,\s*\[sp(?:,\s*#0x0*0)?\]", body)),
        "arg_buf_sp_490": bool(re.search(
            r"add\s+x1,\s*sp,\s*#0x490", body)),
        "arg_ctx_x19": bool(re.search(r"mov\s+x3,\s*x19", body)),
        "arg_outer_sp_100": bool(re.search(
            r"add\s+x4,\s*sp,\s*#0x100", body)),
        "stores_return_saved_x0": bool(re.search(
            r"str\s+w0,\s*\[sp(?:,\s*#0x0*0)?\]", body)),
        "restores_all": bool(re.search(r"add\s+sp,\s*sp,\s*#0x100", body)),
        "resume_40e1f858": bool(re.search(r"b 40e1f858", body)),
    }


def hook_coast(lines):
    body = "\n".join(lines)
    call_idx = next((i for i, ln in enumerate(lines)
                     if re.search(r"bl .*z8p_r19_err_coast", ln)), None)
    after = "\n".join(lines[call_idx + 1:]) if call_idx is not None else ""
    return {
        "frame_0x100": bool(re.search(r"sub\s+sp,\s*sp,\s*#0x100", body)),
        "saves_nzcv_at_f8": bool(re.search(
            r"str\s+x30,\s*\[sp,\s*#(?:0xf8|248)\]", body)),
        "arg_raw_w0_passthrough": re.search(
            r"mov\s+w0,\s*w25", body) is None,
        "arg_g_x26": bool(re.search(r"mov\s+x1,\s*x26", body)),
        "call_coast": call_idx is not None,
        "writes_saved_x0_0": bool(re.search(
            r"str\s+w0,\s*\[sp(?:,\s*#0x0*0)?\]", after)),
        "restores_nzcv": bool(re.search(r"msr\s+nzcv,\s*x30", after)),
        "replays_str_w0_x26_0c": bool(re.search(
            r"str\s+w0,\s*\[x26,\s*#(?:0xc|12)\]", after)),
        "resume_40dffc7c": bool(re.search(r"b 40dffc7c", after)),
    }


def hook_s1_eye(lines):
    """05.29.00 S1-W trampoline @ 0x40E15FBC: GPR-only save/restore, one C
    call, replays the displaced `mov w0, #1`, resumes at 0x40E15FC0."""
    body = "\n".join(lines)
    return {
        "has_frame": bool(re.search(r"sub\s+sp,\s*sp,\s*#", body) or
                          re.search(r"stp\s+x\d+,\s*x\d+,\s*\[sp,\s*#-", body)),
        "saves_gpr": bool(re.search(r"\b(?:stp|str)\s+x\d+", body)),
        "calls_on_traw_done": bool(re.search(
            r"bl\s+.*z8p_s1_on_traw_done", body)),
        "restores_gpr": bool(re.search(r"\b(?:ldp|ldr)\s+x\d+", body)),
        "restores_frame": bool(re.search(
            r"add\s+sp,\s*sp,\s*#|ldp\s+x\d+,\s*x\d+,\s*\[sp\],\s*#", body)),
        "replays_mov_w0_1": bool(re.search(
            r"\bmov\s+w0,\s*#(?:0x)?1\b|\borr\s+w0,\s*wzr,\s*#(?:0x)?1\b",
            body)),
        "resume_40e15fc0": bool(re.search(r"\bb\s+(?:0x)?40e15fc0\b", body)),
        "no_simd_fp_regs": not re.search(
            r"\b(?:[qdsv]\d+|fpcr|fpsr)\b", body),
    }


def source_mmio(pattern):
    hits = []
    for p in sorted(SRC.iterdir()):
        if p.suffix.lower() not in (".c", ".h", ".s", ".py"):
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for n, line in enumerate(text.splitlines(), 1):
            if re.search(pattern, line, re.IGNORECASE):
                hits.append(f"{p.name}:{n}: {line.strip()[:120]}")
    return hits


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--objdir", type=pathlib.Path, default=pathlib.Path("build_rel0453"))
    ap.add_argument("--bin", type=pathlib.Path,
                    default=pathlib.Path("build_rel0453/z8_probe_linked.bin"))
    ap.add_argument("--elf", type=pathlib.Path,
                    default=pathlib.Path("build_rel0453/z8_probe.elf"))
    ap.add_argument("--json", type=pathlib.Path, default=None)
    args = ap.parse_args()

    combined = args.objdir / "z8_probe_combined.o"
    hooks = args.objdir / "z8_probe_hooks.o"
    neon_obj = args.objdir / "z8ai_infer_neon.o"
    npd_neon_obj = args.objdir / "z8_npd_infer_neon.o"
    npd_obj = args.objdir / "z8_probe_npd.o"

    per_object = {}
    nonworker_ok = True
    for name in NON_WORKER_OBJECTS:
        path = args.objdir / name
        if not path.exists():
            per_object[name] = {"present": False, "simd_fp": 0,
                                "optional": name in OPTIONAL_OBJECTS}
            if name not in OPTIONAL_OBJECTS:
                nonworker_ok = False
            continue
        if name == "z8_probe_hooks.o":
            # Hook #14 trampoline has the one approved q/fpsr/fpcr save/
            # restore; all other trampolines stay pure GPR.
            hblocks = _function_blocks(objdump(path))
            ins = 0
            bad = []
            for fname, blines in hblocks.items():
                if fname == "z8_probe_npd_trampoline":
                    for ln in blines:
                        m = LINE_RE.match(ln)
                        if not m:
                            continue
                        rest = COMMENT_RE.sub("", m.group(3).strip())
                        if not rest:
                            continue
                        ins += 1
                        reason = audit_npd_trampoline_line(" ".join(rest.split()))
                        if reason is not None:
                            bad.append({"function": fname,
                                        "insn": " ".join(rest.split()),
                                        "reason": reason})
                else:
                    i2, b2, _ = audit_text("\n".join(blines))
                    ins += i2
                    bad.extend(dict(x, function=fname) for x in b2)
        else:
            ins, bad, _ = audit_text(objdump(path))
        per_object[name] = {"present": True, "instructions": ins,
                            "simd_fp": len(bad), "bad": bad[:10]}
        if bad:
            nonworker_ok = False

    # 04.71 Pure Hardware NPU+IPU: z8ai_infer_neon.o stays retired.
    if neon_obj.exists():
        _old_neon = audit_neon_worker(objdump(neon_obj))
        neon_ok = False
    else:
        _old_neon = {"instructions": 0, "fp": [], "sdot_udot": [],
                     "mmio": [], "pmu": [], "integer_neon_ops": [],
                     "lines": []}
        neon_ok = True

    # 04.85.00: z8_npd_infer_neon.o is the ONLY object allowed to contain
    # Advanced SIMD (integer-only NEON; zero FP anywhere).
    neon_present = npd_neon_obj.exists()
    if neon_present:
        neon = audit_neon_worker(objdump(npd_neon_obj))
    else:
        neon = {"instructions": 0, "fp": [], "sdot_udot": [],
                "mmio": [], "pmu": [], "integer_neon_ops": [], "lines": []}
    npd_neon_ok = bool(neon_present and not neon["fp"] and
                       not neon["sdot_udot"] and not neon["mmio"] and
                       not neon["pmu"] and neon["integer_neon_ops"])

    # R19: the Hook #7/#8 object must contain ZERO integer division.  The
    # Animal runtime-divisor scaling is isolated in z8_probe_r19_animal.o.
    vote_obj = args.objdir / "z8_probe_r19.o"
    div_hits = audit_division(objdump(vote_obj)) if vote_obj.exists() else [
        "z8_probe_r19.o missing"]
    r20_obj = args.objdir / "z8_probe_r20.o"
    div_hits_r20 = audit_division(objdump(r20_obj)) if r20_obj.exists() else [
        "z8_probe_r20.o missing"]
    static_obj = args.objdir / "z8_probe_static_af.o"
    # 05.29.00: static_af / rev objects are optional (gc-sections'd out of the
    # firmware blob); when present they still must be division-free.
    div_hits_static = (audit_division(objdump(static_obj))
                       if static_obj.exists() else [])
    rev_obj = args.objdir / "z8_probe_rev.o"
    div_hits_rev = (audit_division(objdump(rev_obj))
                    if rev_obj.exists() else [])
    s1_obj = args.objdir / "z8_probe_s1.o"
    s1_ins, s1_bad, _ = (audit_text(objdump(s1_obj)) if s1_obj.exists()
                         else (0, [{"insn": "z8_probe_s1.o missing",
                                    "reason": "object missing"}], []))
    np2k_obj = args.objdir / "z8_probe_np2k.o"
    div_hits_np2k = (audit_division(objdump(np2k_obj))
                     if np2k_obj.exists() else ["z8_probe_np2k.o missing"])
    div_hits_npd = (audit_division(objdump(npd_obj))
                    if npd_obj.exists() else ["z8_probe_npd.o missing"])

    hook_text = objdump(hooks)
    hook_blocks = _function_blocks(hook_text)
    hook_bad = []
    hook_ins = 0
    hook_lines = []
    for fname, blines in hook_blocks.items():
        if fname == "z8_probe_npd_trampoline":
            # dedicated save/restore allowance checked below
            for ln in blines:
                m = LINE_RE.match(ln)
                if not m:
                    continue
                rest = COMMENT_RE.sub("", m.group(3).strip())
                if rest:
                    hook_ins += 1
        else:
            ins, bad, lines = audit_text("\n".join(blines))
            hook_ins += ins
            hook_lines.extend(lines)
            for b in bad:
                hook_bad.append(dict(b, function=fname))

    def sym_lines(name):
        txt = objdump(hooks, name)
        _, bad, lines = audit_text(txt)
        return bad, lines

    cand_bad, cand_lines = sym_lines("z8_probe_cand_tap_trampoline")
    vote_bad, vote_lines = sym_lines("z8_probe_r19_vote_trampoline")
    coast_bad, coast_lines = sym_lines("z8_probe_r19_err_trampoline")
    s1_tramp_bad, s1_tramp_lines = sym_lines("z8_probe_s1_trampoline")
    h6 = hook6(cand_lines)
    hv = hook_vote(vote_lines)
    hc = hook_coast(coast_lines)
    hs1 = hook_s1_eye(s1_tramp_lines)

    # 04.66.00 H1/H2/H3 structural checks: full GPR save/restore frame,
    # exactly one C consumer call, the displaced stock instruction and the
    # stock continuation.
    def hook_dual(lines, consumer, displaced, resume):
        txt = "\n".join(ln for ln in lines)
        return {
            "has_frame": any(re.search(r"sub\s+sp,\s*sp,\s*#0x100", ln)
                             for ln in lines),
            "calls_consumer": consumer in txt,
            "replays_displaced": all(tok in txt for tok in displaced),
            "resumes_stock": resume in txt,
        }

    h1s = hook_dual(sym_lines("z8_probe_h1_trampoline")[1],
                    "z8p_h1_safe_launch",
                    ("x19, #40",), "40feba24")
    h2s = hook_dual(sym_lines("z8_probe_h2_trampoline")[1],
                    "z8p_h2_people_capture",
                    ("sp, sp, #0xa0",), "40fe76ac")
    h3s = hook_dual(sym_lines("z8_probe_h3_trampoline")[1],
                    "z8p_h3_bird_capture",
                    ("sp, sp, #0xb0",), "40fe7e6c")
    s2_bad, s2_lines = sym_lines("z8_probe_s2_trampoline")
    h13s = hook_s2(s2_lines)
    npd_txt = objdump(hooks, "z8_probe_npd_trampoline")
    _, npd_struct_bad, npd_lines = audit_text(npd_txt, allow_simd=True)
    npd_bad = audit_npd_trampoline_lines(npd_lines)
    # Structural audit must not treat q save/restore/fpsr as violations.
    npd_lines_struct = " ".join(npd_lines)
    # re-split by instruction lines for hook_npd()
    npd_lines_for_struct = [" ".join(ln.split()) for ln in npd_lines]
    h14s = hook_npd(npd_lines_for_struct)
    for b in npd_bad:
        hook_bad.append(dict(b, function="z8_probe_npd_trampoline"))

    elf_ins = 0
    elf_bad_outside = []
    elf_fp_anywhere = []
    elf_fp_sysreg_outside = []
    elf_simd_allowed = 0
    elf_at_s1e1r = []
    elf_par_el1 = []
    neon_funcs = set()
    if npd_neon_obj.exists():
        try:
            for ln in run([NM, "--defined-only",
                           str(npd_neon_obj)]).splitlines():
                pp = ln.split()
                if len(pp) >= 3 and pp[-2].lower() in ("t", "w"):
                    neon_funcs.add(pp[-1])
        except SystemExit:
            neon_funcs = set()
    if args.elf.exists():
        dis = objdump(args.elf)
        # 04.53.01 P0 HARD GUARANTEE: no translation probe may ever be linked.
        for line in dis.splitlines():
            if re.search(r"\bat\s+s1e1r\b", line, re.IGNORECASE):
                elf_at_s1e1r.append(line.strip())
            if re.search(r"\bpar_el1\b", line, re.IGNORECASE):
                elf_par_el1.append(line.strip())
        # Per-function SIMD/FP attribution:
        #   * ZERO FP mnemonics anywhere;
        #   * integer SIMD ONLY in functions from z8_npd_infer_neon.o;
        #   * q save/restore + fpsr/fpcr ONLY in z8_probe_npd_trampoline.
        cur = None
        for line in dis.splitlines():
            fm = FUNC_RE.match(line.strip())
            if fm:
                cur = fm.group(2)
                continue
            mm = LINE_RE.match(line)
            if not mm:
                continue
            rest = COMMENT_RE.sub("", mm.group(3).strip())
            if not rest:
                continue
            elf_ins += 1
            parts = rest.split(None, 1)
            base = parts[0].lower().split(".")[0]
            if is_fp_mnemonic(base):
                elf_fp_anywhere.append({"function": cur, "insn": rest})
            if re.search(r"\b(?:fpcr|fpsr)\b", rest):
                if not (cur == "z8_probe_npd_trampoline" and
                        audit_npd_trampoline_line(rest) is None):
                    elf_fp_sysreg_outside.append(
                        {"function": cur, "insn": rest})
            if cur == "z8_probe_npd_trampoline":
                reason = audit_npd_trampoline_line(rest)
                if reason is not None:
                    elf_bad_outside.append(
                        {"function": cur, "insn": rest, "reason": reason})
            elif cur in neon_funcs:
                aw = audit_neon_worker(f"0: 0 {rest}")
                if aw["fp"] or aw["sdot_udot"] or aw["mmio"] or aw["pmu"]:
                    elf_bad_outside.append({
                        "function": cur, "insn": rest,
                        "reason": "non-integer/forbidden SIMD in NEON object",
                    })
                elif (base in NEON or SIMD_OPERAND_RE.search(rest)):
                    elf_simd_allowed += 1
            else:
                _, one_bad, _ = audit_text(f"0: 0 {rest}", allow_simd=False)
                if one_bad:
                    elf_bad_outside.append(
                        {"function": cur, "insn": rest,
                         "reason": one_bad[0]["reason"]})

    # --- static call graph: no hook may reach z8ai_* -------------------
    ranges = symbol_ranges(args.elf) if args.elf.exists() else {}
    elf_disasm = objdump(args.elf) if args.elf.exists() else ""
    graph = _edge_graph(elf_disasm, ranges) if args.elf.exists() else {}
    hook_reach = {}
    hook_reaches_ai = []
    for hname in HOOK_SYMBOLS:
        reach = reachable(graph, hname)
        ai = sorted(n for n in reach if n.startswith("z8ai_"))
        hook_reach[hname] = {"reachable": len(reach), "z8ai": ai}
        if ai:
            hook_reaches_ai.append(hname)
    probe_len = len(args.bin.read_bytes()) if args.bin.exists() else 0
    npd_reach, npd_nikon_bad = (
        hook_npd_no_nikon(elf_disasm, graph, 0x40BA0000,
                          0x40BA0000 + probe_len)
        if args.elf.exists() else (set(), ["elf missing"]))

    # 04.71 Pure Hardware NPU+IPU: zero z8ai_* symbols or callers in ELF!
    z8ai_syms = sorted(n for n in ranges if n.startswith("z8ai_"))
    callers = sorted(n for n, t in graph.items()
                     if "z8ai_infer_guarded" in t)
    worker_ok = (not callers and not z8ai_syms)

    retired = sorted(n for n in RETIRED
                     if n in hook_text or n in objdump(combined) or
                     n in graph)
    def operands_only(ln: str) -> str:
        return re.sub(r"<[^>]*>", "", ln)

    full_lines = neon["lines"]
    dis_15c8 = [ln for ln in full_lines
                if re.search(r"0x15c8", operands_only(ln), re.IGNORECASE)]
    dis_1548 = [ln for ln in full_lines
                if re.search(r"0x1548", operands_only(ln), re.IGNORECASE)]
    src_15c8 = source_mmio(r"0x15c8")
    src_1548 = source_mmio(r"0x1548")
    src_pmu = source_mmio(r"pmcr_el0|pmccntr_el0|pmovsclr_el0|pmselr_el0")
    ro = args.objdir / "hooks_rodata.bin"
    if ro.exists():
        ro.unlink()
    res = subprocess.run([OBJCOPY, "-O", "binary", "--only-section=.rodata",
                          str(hooks), str(ro)], check=False,
                         capture_output=True, text=True)
    rodata_bytes = ro.stat().st_size if (res.returncode == 0 and ro.exists()) else 0
    stack_hook = (_stack_frame_size(objdump(npd_obj),
                                    "z8p_npd_on_grid_done")
                  if npd_obj.exists() else -1)
    stack_neon = (_stack_frame_size(objdump(npd_neon_obj),
                                    "z8_npd_infer_q7_neon")
                  if neon_present else -1)
    stack_s1 = (_stack_frame_size(objdump(s1_obj), "z8p_s1_on_traw_done")
                if s1_obj.exists() else -1)
    np2k_dis = objdump(np2k_obj) if np2k_obj.exists() else ""
    stack_np2k_cap = (_stack_frame_size(np2k_dis, "np2k_capture_common")
                      if np2k_obj.exists() else -1)
    stack_bird_h2 = (_stack_frame_size(np2k_dis,
                                       "np2k_upstream_bird_h2_inject")
                     if np2k_obj.exists() else -1)
    stack_bird_h3 = (_stack_frame_size(np2k_dis,
                                       "np2k_upstream_bird_h3_inject")
                     if np2k_obj.exists() else -1)
    stack_bird_run = (_stack_frame_size(np2k_dis, "np2k_bird_up_run")
                      if np2k_obj.exists() else -1)
    stack_bird_solve = (_stack_frame_size(np2k_dis, "np2k_bird_up_solve")
                        if np2k_obj.exists() else -1)
    stack_bird_h2_chain = (
        stack_np2k_cap + stack_bird_h2 + stack_bird_run + stack_bird_solve
        if min(stack_np2k_cap, stack_bird_h2, stack_bird_run,
               stack_bird_solve) >= 0 else -1)
    stack_bird_h3_chain = (
        stack_np2k_cap + stack_bird_h3 + stack_bird_run + stack_bird_solve
        if min(stack_np2k_cap, stack_bird_h3, stack_bird_run,
               stack_bird_solve) >= 0 else -1)

    checks = {
        "nonworker_objects_present": all(v["present"] for v in per_object.values()),
        "servo_e530_guard_linked": all(n in ranges for n in (
            "z8_probe_servo_op3_e530_trampoline",
            "z8p_servo_op3_guard_e530_hook")),
        "zero_simd_fp_nonworker_objects": nonworker_ok,
        "zero_simd_fp_hooks_object": not hook_bad,
        "zero_simd_fp_hook6": not cand_bad,
        "hook6_structural": all(h6.values()),
        "zero_simd_fp_hook_vote": not vote_bad,
        "zero_division_r19_vote_object": not div_hits,
        "zero_division_r20_geometry_object": not div_hits_r20,
        "zero_division_static_af_object": not div_hits_static,
        "zero_division_rev_brake_object": not div_hits_rev,
        "zero_division_np2k_object": not div_hits_np2k,
        "zero_division_npd_object": not div_hits_npd,
        "hook_vote_structural": all(hv.values()),
        "zero_simd_fp_hook_coast": not coast_bad,
        "hook_coast_structural": all(hc.values()),
        "zero_simd_fp_s1_object": not s1_bad,
        "s1_stack_lt_1024": 0 <= stack_s1 < 1024,
        "np2k_bird_up_stacks_lt_1024": all(
            0 <= v < 1024 for v in (stack_np2k_cap, stack_bird_h2,
                                    stack_bird_h3, stack_bird_run,
                                    stack_bird_solve)),
        "np2k_bird_call_chains_lt_1024": (
            0 <= stack_bird_h2_chain < 1024 and
            0 <= stack_bird_h3_chain < 1024),
        "zero_simd_fp_hook_s1_eye": not s1_tramp_bad,
        "hook_s1_eye_structural": all(hs1.values()),
        "hook_h1_structural": all(h1s.values()),
        "hook_h2_structural": all(h2s.values()),
        "hook_h3_structural": all(h3s.values()),
        "zero_simd_fp_hook_s2": not s2_bad,
        "hook_s2_structural": all(h13s.values()),
        "zero_simd_fp_hook_npd": not npd_bad,
        "hook_npd_structural": all(h14s.values()),
        "hook_npd_zero_nikon_calls": not npd_nikon_bad,
        "hook_npd_reaches_on_grid_done":
            "z8p_npd_on_grid_done" in npd_reach,
        "neon_object_retired_0471": neon_ok and not neon_obj.exists(),
        "npd_neon_object_present": neon_present,
        "npd_neon_zero_fp": not neon["fp"],
        "npd_neon_zero_sdot_udot": not neon["sdot_udot"],
        "npd_neon_zero_mmio": not neon["mmio"],
        "npd_neon_zero_pmu": not neon["pmu"],
        "npd_neon_integer_ops": bool(neon["integer_neon_ops"]),
        "neon_zero_fp": not neon["fp"],
        "neon_zero_sdot_udot": not neon["sdot_udot"],
        "neon_zero_mmio": not neon["mmio"],
        "neon_zero_pmu": not neon["pmu"],
        "zero_fp_mnemonics_anywhere": not elf_fp_anywhere,
        "zero_fp_sysreg_outside_trampoline": not elf_fp_sysreg_outside,
        "hook_npd_stack_lt_1024": 0 <= stack_hook < 1024,
        "neon_stack_lt_1024": 0 <= stack_neon < 1024,
        "zero_z8ai_symbols_in_elf": not z8ai_syms,
        "elf_present": args.elf.exists(),
        "elf_nonempty": elf_ins > 0,
        "elf_zero_simd_fp_everywhere": not elf_bad_outside,
        "zero_at_s1e1r_elf": not elf_at_s1e1r,
        "zero_par_el1_elf": not elf_par_el1,
        "no_hook_reaches_z8ai": not hook_reaches_ai,
        "ai_callers_are_worker_paths": worker_ok,
        "retired_symbols_absent": not retired,
        "zero_15c8_disassembly": not dis_15c8,
        "zero_15c8_sources": not src_15c8,
        "zero_1548_disassembly": not dis_1548,
        "zero_1548_sources": not src_1548,
        "zero_pmu_sources": not src_pmu,
        "no_rodata_colour_table": rodata_bytes == 0,
    }
    failed = sorted(k for k, v in checks.items() if not v)
    status = "PASS" if not failed else "FAIL"
    report = {
        "schema": "z8br-stage-r19-asm-audit/v1",
        "status": status,
        "objects": per_object,
        "neon_worker": {
            "object": str(npd_neon_obj),
            "instructions": neon["instructions"],
            "fp_count": len(neon["fp"]),
            "fp": neon["fp"][:20],
            "sdot_udot_count": len(neon["sdot_udot"]),
            "sdot_udot": neon["sdot_udot"][:20],
            "mmio": neon["mmio"][:20],
            "pmu": neon["pmu"][:20],
            "integer_neon_ops": neon["integer_neon_ops"],
        },
        "stack_frames": {
            "z8p_npd_on_grid_done": stack_hook,
            "z8_npd_infer_q7_neon": stack_neon,
            "z8p_s1_on_traw_done": stack_s1,
            "np2k_capture_common": stack_np2k_cap,
            "np2k_upstream_bird_h2_inject": stack_bird_h2,
            "np2k_upstream_bird_h3_inject": stack_bird_h3,
            "np2k_bird_up_run": stack_bird_run,
            "np2k_bird_up_solve": stack_bird_solve,
            "np2k_bird_h2_chain": stack_bird_h2_chain,
            "np2k_bird_h3_chain": stack_bird_h3_chain,
            "limit_bytes": 1024,
        },
        "hooks_special_audit": {
            "bad": hook_bad[:20],
            "hook_npd_structural_bad": npd_struct_bad[:10],
        },
        "elf": {"path": str(args.elf), "instructions": elf_ins,
                "simd_outside_z8ai": elf_bad_outside[:20],
                "allowed_integer_simd_lines": elf_simd_allowed,
                "fp_mnemonics_anywhere": elf_fp_anywhere[:20],
                "fp_sysreg_outside_trampoline": elf_fp_sysreg_outside[:20],
                "at_s1e1r_count": len(elf_at_s1e1r),
                "at_s1e1r": elf_at_s1e1r[:20],
                "par_el1_count": len(elf_par_el1),
                "par_el1": elf_par_el1[:20]},
        "r20_geometry_division": {"count": len(div_hits_r20),
                                  "hits": div_hits_r20[:10]},
        "static_af_division": {"count": len(div_hits_static),
                               "hits": div_hits_static[:10]},
        "rev_brake_division": {"count": len(div_hits_rev),
                               "hits": div_hits_rev[:10]},
        "np2k_division": {"count": len(div_hits_np2k),
                          "hits": div_hits_np2k[:10]},
        "npd_division": {"count": len(div_hits_npd),
                         "hits": div_hits_npd[:10]},
        "r19_vote_division": {"count": len(div_hits),
                              "instructions": div_hits[:20]},
        "hook6": h6,
        "hook_vote": hv,
        "hook_coast": hc,
        "hook_s1_eye": hs1,
        "s1_object": {"instructions": s1_ins, "simd_fp": s1_bad[:10]},
        "hook_h1": h1s,
        "hook_h2": h2s,
        "hook_h3": h3s,
        "hook_s2": h13s,
        "hook_npd": h14s,
        "hook_npd_zero_nikon_calls": {
            "bad": npd_nikon_bad[:20],
            "reachable": sorted(npd_reach) if npd_reach else [],
        },
        "hook_call_graph": hook_reach,
        "hook_reaches_z8ai": hook_reaches_ai,
        "ai_infer_guarded_callers": callers,
        "retired_symbols": retired,
        "refs_15c8": {"disassembly": dis_15c8[:20],
                      "sources": src_15c8[:20],
                      "source_hits": len(src_15c8)},
        "refs_1548": {"disassembly": dis_1548[:20],
                      "sources": src_1548[:20],
                      "source_hits": len(src_1548)},
        "pmu_sources": src_pmu[:20],
        "hooks_rodata_bytes": rodata_bytes,
        "checks": checks,
        "failed": failed,
    }
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"R19 strict audit {status}: nonworker_simd_fp="
          f"{sum(v.get('simd_fp', 0) for v in per_object.values())}, "
          f"hook_insn={hook_ins}, neon_insn={neon['instructions']}, "
          f"neon_fp={len(neon['fp'])}, neon_dot={len(neon['sdot_udot'])}, "
          f"neon_ops={neon['integer_neon_ops']}, "
          f"elf_insn={elf_ins}, elf_bad_outside={len(elf_bad_outside)}, "
          f"at_s1e1r={len(elf_at_s1e1r)}, par_el1={len(elf_par_el1)}, "
          f"hook_vote={sum(hv.values())}/{len(hv)}, "
          f"r19_div={len(div_hits)}, np2k_div={len(div_hits_np2k)}, "
          f"npd_div={len(div_hits_npd)}, "
          f"hook_coast={sum(hc.values())}/{len(hc)}, "
          f"hook_s1_eye={sum(hs1.values())}/{len(hs1)}, "
          f"static_af_div={len(div_hits_static)}, "
          f"hook6={sum(h6.values())}/{len(h6)}, "
          f"fp_anywhere={len(elf_fp_anywhere)}, "
          f"stack_hook={stack_hook}, stack_neon={stack_neon}, "
          f"ai_callers={callers}")
    if failed:
        print("failed:", failed)
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
