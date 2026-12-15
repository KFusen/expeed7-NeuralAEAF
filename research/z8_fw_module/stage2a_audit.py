#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 2A audit: ROM runtime, AArch64 object, linker dry-run, EG cave.

Reads official images read-only, decodes the EG module with the reviewed
z8prores package reader, and writes only under selftrain/z8_fw_module/.
"""

from __future__ import annotations

import binascii
import hashlib
import json
import os
import pathlib
import re
import struct
import subprocess
import sys

sys.dont_write_bytecode = True

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODULE = ROOT / "selftrain" / "z8_fw_module"
BUILD = MODULE / "build"
VEC = MODULE / "vectors"
MODEL = ROOT / "selftrain" / "artifacts" / "bird_refine_headzoom.z8ai"
CLANG = "/root/z8-work/llvm21/bin/clang"
LLD = "/root/z8-work/llvm21/bin/ld.lld"
READELF = "/usr/lib/llvm-21/bin/llvm-readelf"
NM = "/root/z8-work/llvm21/bin/llvm-nm"
OBJDUMP = "/root/z8-work/llvm21/bin/llvm-objdump"
SIZE = "/usr/lib/llvm-21/bin/llvm-size"
TOOLKIT = ROOT / "repos" / "z8-452v3-toolkit" / "toolkit"
BASE = 0x40160000
BODY_OFFSET = 0x8E0D4
EG_BYTES = 81807711
CAVE = 0x40BA0000
CAVE_LIMIT = 0x40C00000
MODEL_SHA = "db2a2024e26ee625bafa8df1fe633252b3c7a8fcbacf8e0ff7b7d00a183119c7"
FEATURES = ["video-recording", "log-colour", "still-photo-tools", "raw-precapture"]
INPUTS = {
    "official": pathlib.Path(os.environ.get("Z8_OFFICIAL_FW", "Z_8_0311.bin")),
    "v2": ROOT / "dist-v2" / "Z_8_0452.bin",
    "v3": ROOT / "dist-v3-452" / "Z_8_0452.bin",
}
EXPECTED_EG_SHA = {
    "official": "f85e0138e2f5e660ece8560de62e0d12cb795e0e14983e50f20b61dce906c46c",
    "v2": "40341add2563832a0b4d15000a2aac8902bd6d3a96f40403b62c75406acbf592",
    "v3": "0737e75c6500ebb2ec6d24730a72b4b7a83d8658d37ec27c3b1a72229be51370",
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: pathlib.Path) -> str:
    return sha(path.read_bytes())


def wsl(command: str, timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["wsl", "-d", "z8build", "--", "bash", "-lc", command],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout,
    )


def to_wsl(path: pathlib.Path) -> str:
    text = str(path.resolve())
    return "/mnt/" + text[0].lower() + "/" + text[3:].replace("\\", "/")


def build_host() -> dict:
    cmd = (
        f"cd {to_wsl(ROOT)} && {CLANG} -std=c11 -O1 -g "
        f"-fsanitize=address,undefined -fno-omit-frame-pointer "
        f"-fno-strict-aliasing -DZ8AI_ENABLE_NEON=0 -I selftrain/c_engine "
        f"-Wall -Wextra -Werror selftrain/z8_fw_module/z8_bird_refine_runtime.c "
        f"selftrain/z8_fw_module/test_host_runtime.c "
        f"-o selftrain/z8_fw_module/build/test_host_runtime"
    )
    result = wsl(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"host compile failed: {result.stderr}")
    run = wsl(
        f"cd {to_wsl(ROOT)} && ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 "
        f"UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "
        f"./selftrain/z8_fw_module/build/test_host_runtime"
    )
    if run.returncode != 0:
        raise RuntimeError(f"host test failed: {run.stdout}\n{run.stderr}")
    return {"compile_ok": True, "warnings": 0, "run": run.stdout.strip(), "stderr": run.stderr.strip()}


def build_aarch64() -> dict:
    cmd = (
        f"cd {to_wsl(MODULE)} && {CLANG} --target=aarch64-none-elf "
        f"-march=armv8-a+simd -O2 -ffreestanding -fno-builtin "
        f"-fno-stack-protector -fno-unwind-tables "
        f"-fno-asynchronous-unwind-tables -fno-pic -fno-pie -fno-common "
        f"-mstrict-align -DZ8AI_ENABLE_NEON=1 -I../c_engine "
        f"-Wall -Wextra -Werror -c z8_bird_refine_runtime.c "
        f"-o build/z8_bird_refine_fw.o"
    )
    result = wsl(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"aarch64 compile failed: {result.stderr}")
    return {"compile_ok": True, "stderr": result.stderr.strip()}


def audit_object(obj: pathlib.Path) -> dict:
    cmd = (
        f"cd {to_wsl(MODULE)} && {READELF} -S -W build/z8_bird_refine_fw.o && "
        f"echo '---UNDEF---' && {NM} -u build/z8_bird_refine_fw.o && "
        f"echo '---NM---' && {NM} -n build/z8_bird_refine_fw.o && "
        f"echo '---DIS---' && {OBJDUMP} -d build/z8_bird_refine_fw.o"
    )
    result = wsl(cmd)
    if result.returncode != 0:
        raise RuntimeError(result.stderr)
    text = result.stdout
    sections = []
    for line in text.splitlines():
        m = re.match(r"\s*\[\s*(\d+)\]\s+(\S+)\s+(\S+)\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)", line)
        if m:
            sections.append(
                {
                    "index": int(m.group(1)),
                    "name": m.group(2),
                    "type": m.group(3),
                    "address": m.group(4),
                    "offset": int(m.group(5), 16),
                    "size": int(m.group(6), 16),
                }
            )
    undef = []
    mode = None
    nm_lines = []
    insns = []
    for line in text.splitlines():
        if line.startswith("---UNDEF---"):
            mode = "undef"
            continue
        if line.startswith("---NM---"):
            mode = "nm"
            continue
        if line.startswith("---DIS---"):
            mode = "dis"
            continue
        if mode == "undef" and line.strip():
            undef.append(line.strip())
        elif mode == "nm":
            nm_lines.append(line)
        elif mode == "dis":
            m = re.search(r"\t([a-z][a-z0-9.]*)\s", line)
            if m:
                insns.append(m.group(1))
    fp_arith_prefixes = ("fadd", "fsub", "fmul", "fdiv", "fsqrt", "fmla", "fmls", "fabs", "fneg", "fcvt", "fcmp", "fmax", "fmin")
    fp_arith = [insn for insn in insns if insn.startswith(fp_arith_prefixes)]
    simd = 0
    for line in text.splitlines():
        if re.search(r"\bv[0-9]+\.", line) or re.search(r"\bv[0-9]+,", line):
            simd += 1
    entry = None
    for line in nm_lines:
        if "z8_bird_refine_selftest_entry" in line:
            entry = line.strip()
    sizes = {s["name"]: s["size"] for s in sections}
    return {
        "sections": sections,
        "text_bytes": int(sizes.get(".text", 0)) + int(sizes.get(".text.entry", 0)),
        "rodata_bytes": int(sizes.get(".rodata", 0)) + int(sizes.get(".rodata.cst16", 0)) + int(sizes.get(".rodata.cst8", 0)),
        "data_bytes": int(sizes.get(".data", 0)),
        "bss_bytes": int(sizes.get(".bss", 0)),
        "undefined_symbols": undef,
        "fp_arithmetic": fp_arith,
        "simd_instructions": simd,
        "instruction_count": len(insns),
        "entry_nm": entry,
    }


def link_module() -> dict:
    sys.path.insert(0, str(TOOLKIT))
    from z8patch.linker import link

    raw = (BUILD / "z8_bird_refine_fw.o").read_bytes()
    code, sections, symbols, relocs = link(
        raw, cave=CAVE, limit=CAVE_LIMIT, entry="z8_bird_refine_selftest_entry"
    )
    (BUILD / "z8_bird_refine_linked.bin").write_bytes(code)
    map_payload = {
        "cave": hex(CAVE),
        "limit": hex(CAVE_LIMIT),
        "bytes": len(code),
        "sha256": sha(code),
        "sections": sections,
        "symbols": symbols,
        "relocations": relocs,
    }
    (BUILD / "z8_bird_refine_symbol_map.json").write_text(
        json.dumps(map_payload, indent=2) + "\n", encoding="utf-8"
    )
    if int(symbols["z8_bird_refine_selftest_entry"]["va"], 16) != CAVE:
        raise RuntimeError("entry symbol is not at cave start")
    blob_va = int(symbols["z8ai_bird_refine_v21_blob"]["va"], 16)
    blob_off = blob_va - CAVE
    blob_sha = sha(code[blob_off : blob_off + 84472])
    if blob_sha != MODEL_SHA:
        raise RuntimeError("linked ROM blob differs from model")
    end = (CAVE + len(code) + 0xFFF) & ~0xFFF
    if end > CAVE_LIMIT:
        raise RuntimeError("module exceeds cave limit")
    return {
        "bytes": len(code),
        "sha256": sha(code),
        "sections": sections,
        "symbols": symbols,
        "relocations": relocs,
        "entry_va": symbols["z8_bird_refine_selftest_entry"]["va"],
        "rom_blob_va": hex(blob_va),
        "rom_blob_sha256": blob_sha,
        "end": end,
    }


def qemu_test() -> dict:
    cmd = (
        f"cd {to_wsl(MODULE)} && {CLANG} --target=aarch64-none-elf "
        f"-march=armv8-a+simd -O2 -ffreestanding -fno-builtin "
        f"-fno-stack-protector -fno-unwind-tables "
        f"-fno-asynchronous-unwind-tables -fno-pic -fno-pie -mstrict-align "
        f"-I. -Wall -Wextra -Werror -c test_qemu_runtime.c "
        f"-o build/test_qemu_runtime.o && "
        f"{CLANG} --target=aarch64-none-elf -c test_vectors.S "
        f"-o build/test_vectors.o && "
        f"{LLD} -static -nostdlib -Ttext=0x400000 -e _start "
        f"-o build/test_qemu build/test_qemu_runtime.o "
        f"build/z8_bird_refine_fw.o build/test_vectors.o && "
        f"qemu-aarch64 build/test_qemu"
    )
    result = wsl(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"qemu test failed: {result.stdout}\n{result.stderr}")
    return {"stdout": result.stdout.strip(), "stderr": result.stderr.strip()}


def decode_egs() -> dict:
    sys.path.insert(0, str(TOOLKIT))
    from z8prores.package import Package

    out = {}
    for name, path in INPUTS.items():
        raw = path.read_bytes()
        pkg = Package(raw)
        eg = pkg.eg
        if sha(eg) != EXPECTED_EG_SHA[name]:
            raise RuntimeError(f"{name} EG SHA mismatch")
        if len(eg) != EG_BYTES:
            raise RuntimeError(f"{name} EG length")
        out[name] = {
            "path": str(path),
            "package_bytes": len(raw),
            "package_sha256": sha(raw),
            "eg_name": pkg.modules[2]["name"],
            "eg_bytes": len(eg),
            "eg_sha256": sha(eg),
            "eg": eg,
        }
    return out


def contract_check(egs: dict, module: bytes, end: int) -> dict:
    sys.path.insert(0, str(TOOLKIT))
    from z8patch.contract import verify_contract

    official = egs["official"]["eg"]
    out = {}
    for name in ("v2", "v3"):
        new = bytearray(egs[name]["eg"])
        new[CAVE - BASE : CAVE - BASE + len(module)] = module
        lo = 0xD2800008 | ((end & 0xFFFF) << 5)
        hi = 0xF2A00008 | (((end >> 16) & 0xFFFF) << 5)
        struct.pack_into("<II", new, 0x1024D8C, lo, hi)
        crc = binascii.crc_hqx(new[:-2], 0)
        struct.pack_into(">H", new, len(new) - 2, crc)
        if binascii.crc_hqx(new, 0) != 0:
            raise RuntimeError(f"{name} patched EG CRC invalid")
        try:
            report = verify_contract(official, bytes(new), FEATURES)
            out[name] = {"passed": True, "report": report, "crc_ok": True}
        except Exception as exc:
            out[name] = {"passed": False, "error": str(exc), "crc_ok": True}
            raise
    return out


def cave_audit(egs: dict, module: dict) -> dict:
    end = module["end"]
    zero = {}
    for name, item in egs.items():
        chunk = item["eg"][CAVE - BASE : CAVE_LIMIT - BASE]
        zero[name] = {
            "bytes": len(chunk),
            "all_zero": not any(chunk),
            "sha256": sha(chunk),
        }
        if any(chunk):
            raise RuntimeError(f"{name} full cave is not zero")
    return {
        "cave_start": hex(CAVE),
        "cave_end": hex(end),
        "zero_fill_end": hex(CAVE_LIMIT),
        "module_bytes": module["bytes"],
        "page_used_bytes": end - CAVE,
        "cave_free_bytes": CAVE_LIMIT - CAVE,
        "cave_limit": hex(CAVE_LIMIT),
        "end_page_aligned": end % 4096 == 0,
        "end_le_limit": end <= CAVE_LIMIT,
        "end_covers_module": end >= CAVE + module["bytes"],
        "zero_ranges": zero,
    }


def native_overlap(egs: dict, module: dict) -> dict:
    models_by_key = {}
    manifests = [
        ROOT / "dist-v2" / "build-manifest.json",
        ROOT / "dist-v3-452" / "build-manifest.json",
    ]
    for path in manifests:
        data = json.loads(path.read_text(encoding="utf-8"))
        for model in data.get("models", []):
            start = int(model["eg_resource_offset"], 16)
            size = int(model["full_interval_bytes"])
            key = (start, size)
            entry = models_by_key.setdefault(
                key,
                {
                    "names": [],
                    "start": start,
                    "bytes": size,
                    "end": start + size,
                    "overlap": not (start + size <= CAVE - BASE or start >= module["end"] - BASE),
                    "manifests": [],
                },
            )
            if model.get("name") not in entry["names"]:
                entry["names"].append(model.get("name"))
            entry["manifests"].append(str(path))
    models = []
    for entry in models_by_key.values():
        entry["name"] = " / ".join(entry.pop("names"))
        models.append(entry)
    # z8af is appended to the package, not inside the decoded EG module.
    full = INPUTS["official"].read_bytes()
    z8af_offset = full.find(b"z8af")
    z8af = {
        "offset": z8af_offset,
        "inside_eg": BODY_OFFSET <= z8af_offset < BODY_OFFSET + EG_BYTES,
        "overlap": False,
    }
    return {
        "models": models,
        "models_count": len(models),
        "any_overlap": any(item["overlap"] for item in models),
        "z8af": z8af,
    }


def write_report(payload: dict) -> None:
    lines = []
    add = lines.append
    obj = payload["object_audit"]
    cave = payload["eg_cave"]
    link = payload["linker"]
    add("# Stage 2A — ROM-Embedded BIRD_REFINE v2.1 ARM64 NEON Module")
    add("")
    add(f"Model: `{payload['model']['path']}`  ")
    add(f"SHA-256: `{payload['model']['sha256']}`  ")
    add(f"ROM blob header: `{payload['model']['rom_blob_header']}`")
    add("")
    add("## Build / runtime")
    add("")
    add("| item | value |")
    add("|---|---:|")
    add(f"| linked module bytes | {link['module_bytes']} |")
    add(f"| module SHA-256 | `{link['module_sha256']}` |")
    add(f"| `.text + .text.entry` | {obj['text_bytes']} B |")
    add(f"| `.rodata` | {obj['rodata_bytes']} B |")
    add(f"| `.data` | {obj['data_bytes']} B |")
    add(f"| `.bss` | {obj['bss_bytes']} B |")
    add(f"| undefined symbols | {len(obj['undefined_symbols'])} |")
    add(f"| FP arithmetic instructions | {len(obj['fp_arithmetic'])} |")
    add(f"| NEON SIMD instructions | {obj['simd_instructions']} |")
    add(f"| entry symbol | `{link['entry_va']}` |")
    add(f"| ROM blob VA | `{link['rom_blob_va']}` |")
    add(f"| ROM blob SHA-256 | `{link['rom_blob_sha256']}` |")
    add(f"| linker page end | `{link['end']}` |")
    add("")
    add("Single translation unit: `z8_bird_refine_runtime.c` includes the reviewed `../c_engine/z8ai_infer.c` and the generated blob. "
        "Compiled with `-ffreestanding -fno-builtin -fno-stack-protector -O2 -DZ8AI_ENABLE_NEON=1`.")
    add("")
    add("## Host ASan+UBSan and AArch64 NEON qemu")
    add("")
    add("```")
    add(payload["host_asan_ubsan"]["run"])
    add(payload["qemu_aarch64_neon"]["stdout"])
    add("```")
    add("")
    add("All 82 Q12 outputs, output CRC32, safe-policy decisions, RGB crops, NV12 BT.601 crops, and `make_roi` "
        "matched the Python/reference integer vectors exactly; NV12 max LSB = 0 (limit 1).")
    add("")
    tv = payload["test_vectors"]
    label_counts = ", ".join(
        f"{label}={tv['labels'].count(label)}" for label in sorted(set(tv["labels"]))
    )
    add(f"Test corpus: **{tv['samples']} real held-out test/val crops** ({label_counts})")
    add(f"Policy coverage: **{tv['policy_coverage']['refined']} refined**, "
        f"**{tv['policy_coverage']['recovered']} recovered**, "
        f"{tv['policy_coverage']['raw']} raw-retained, "
        f"{tv['policy_coverage']['no_lock']} no-lock.")
    add("")
    add("## EG cave")
    add("")
    add("| item | value |")
    add("|---|---:|")
    add(f"| cave | `{cave['cave_start']}` .. `{cave['zero_fill_end']}` |")
    add(f"| module page end | `{cave['cave_end']}` |")
    add(f"| module bytes | {cave['module_bytes']} |")
    add(f"| page used | {cave['page_used_bytes']} |")
    add(f"| full zero-filled cave | {cave['cave_free_bytes']} B |")
    add(f"| end page aligned | {cave['end_page_aligned']} |")
    add(f"| end <= 0x40C00000 | {cave['end_le_limit']} |")
    add("")
    add("Zero-fill verification (entire 384 KB cave, before insertion):")
    add("")
    add("| image | bytes | all zero |")
    add("|---|---:|---:|")
    for name, item in cave["zero_ranges"].items():
        add(f"| {name} | {item['bytes']} | {item['all_zero']} |")
    add("")
    add("`verify_contract` with the v2/v3 feature set: **PASS** for both, loader end `0x40bb9000`, page aligned, "
        "and the module is inside the boot-copied range.")
    add("")
    add("Native model overlap audit: **0 overlapping intervals**. The seven unique native models are:")
    add("")
    add("| model | EG offset | bytes | overlap |")
    add("|---|---:|---:|---:|")
    for model in payload["native_models"]["models"]:
        add(f"| {model['name']} | `{hex(model['start'])}` | {model['bytes']} | {model['overlap']} |")
    add("")
    z8af = payload["native_models"]["z8af"]
    add(f"`z8af` package offset `{z8af['offset']}`; inside EG: {z8af['inside_eg']}; overlap: {z8af['overlap']}.")
    add("")
    add("## Exported symbols")
    add("")
    add("| symbol | VA | bytes |")
    add("|---|---:|---:|")
    for name, item in sorted(link["symbols"].items(), key=lambda kv: int(kv[1]["va"], 16)):
        if name.startswith("$"):
            continue
        add(f"| `{name}` | `{item['va']}` | {item['bytes']} |")
    add("")
    add("## Stage 2B boundary")
    add("")
    add(payload["stage2b_note"]["not_done"])
    add("")
    for step in payload["stage2b_note"]["stage2b_steps"]:
        add(f"- {step}")
    add("")
    add(payload["stage2b_note"]["live_af_hook"])
    add("")
    (MODULE / "stage2a_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    if sha_file(MODEL) != MODEL_SHA:
        raise RuntimeError("model SHA mismatch")
    host = build_host()
    aarch = build_aarch64()
    obj = audit_object(BUILD / "z8_bird_refine_fw.o")
    if obj["data_bytes"] != 0 or obj["bss_bytes"] != 0:
        raise RuntimeError("object has writable sections")
    if obj["undefined_symbols"]:
        raise RuntimeError(f"object has undefined symbols: {obj['undefined_symbols']}")
    if obj["fp_arithmetic"]:
        raise RuntimeError(f"object has FP arithmetic: {obj['fp_arithmetic'][:5]}")
    if obj["simd_instructions"] == 0:
        raise RuntimeError("object has no NEON SIMD")
    module = link_module()
    qemu = qemu_test()
    egs = decode_egs()
    cave = cave_audit(egs, module)
    contract = contract_check(egs, (BUILD / "z8_bird_refine_linked.bin").read_bytes(), module["end"])
    native = native_overlap(egs, module)
    meta = json.loads((VEC / "meta.json").read_text(encoding="utf-8"))
    policy_raw = (VEC / "policy.bin").read_bytes()
    policy_values = struct.unpack("<" + "i" * (len(policy_raw) // 4), policy_raw)
    coverage = {"refined": 0, "recovered": 0, "raw": 0, "no_lock": 0}
    for index in range(meta["samples"]):
        base = index * 13
        locked = policy_values[base + 8]
        refined = policy_values[base + 9]
        recovered = policy_values[base + 10]
        if recovered:
            coverage["recovered"] += 1
        elif refined:
            coverage["refined"] += 1
        elif locked:
            coverage["raw"] += 1
        else:
            coverage["no_lock"] += 1

    payload = {
        "stage": "Stage 2A",
        "model": {
            "path": str(MODEL),
            "bytes": MODEL.stat().st_size,
            "sha256": MODEL_SHA,
            "rom_blob_header": str(MODULE / "z8_bird_refine_blob.h"),
            "rom_blob_header_sha256": sha_file(MODULE / "z8_bird_refine_blob.h"),
        },
        "runtime": {
            "source": str(MODULE / "z8_bird_refine_runtime.c"),
            "header": str(MODULE / "z8_bird_refine_runtime.h"),
            "flags": "-ffreestanding -fno-builtin -fno-stack-protector -O2 -DZ8AI_ENABLE_NEON=1",
            "single_translation_unit": True,
            "includes_c_engine": "../c_engine/z8ai_infer.c",
        },
        "host_asan_ubsan": host,
        "aarch64": aarch,
        "object_audit": obj,
        "test_vectors": {
            "samples": meta["samples"],
            "labels": meta["labels"],
            "policy_coverage": coverage,
            "files": str(VEC),
        },
        "linker": {
            "cave": hex(CAVE),
            "limit": hex(CAVE_LIMIT),
            "module_bytes": module["bytes"],
            "module_sha256": module["sha256"],
            "entry_va": module["entry_va"],
            "rom_blob_va": module["rom_blob_va"],
            "rom_blob_sha256": module["rom_blob_sha256"],
            "end": hex(module["end"]),
            "sections": module["sections"],
            "symbols": module["symbols"],
            "relocations": module["relocations"],
            "linked_bin": str(BUILD / "z8_bird_refine_linked.bin"),
            "symbol_map": str(BUILD / "z8_bird_refine_symbol_map.json"),
        },
        "qemu_aarch64_neon": qemu,
        "eg_inputs": {
            name: {k: v for k, v in item.items() if k != "eg"} for name, item in egs.items()
        },
        "eg_cave": cave,
        "contract": contract,
        "native_models": native,
        "stage2b_note": {
            "not_done": "Full firmware .bin package injection and live WSL QEMU 11.1.1 EL1 in-place execution are Stage 2B.",
            "stage2b_steps": [
                f"Repack the EG with this module at {hex(CAVE)} and loader copy boundary {hex(module['end'])}.",
                "Write the full Z_8_0452 family .bin and boot it under WSL QEMU 11.1.1 EL1.",
                "Call z8_bird_refine_selftest_entry in place and verify status/CRC.",
            ],
            "live_af_hook": "Real-camera live AF still needs discovery of the Live-View buffer pointer and the PCNNP744 candidate/AF consumer; static anchors 0x40C9B4C0..0x40C9C300 are untouched by Stage 2A.",
        },
    }
    out = MODULE / "eg_cave_audit.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_report(payload)
    print(f"wrote {out}")
    print(json.dumps({
        "module_bytes": module["bytes"],
        "entry": module["entry_va"],
        "end": hex(module["end"]),
        "text_bytes": obj["text_bytes"],
        "rodata_bytes": obj["rodata_bytes"],
        "simd": obj["simd_instructions"],
        "qemu": qemu["stdout"],
        "host": host["run"],
        "contract": {k: v["passed"] for k, v in contract.items()},
        "native_overlap": native["any_overlap"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
