#!/usr/bin/env python3
"""Link the Stage 4B probe with the checked ABS-capable linker."""
import argparse
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from z8p_linker import link, LinkError  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("object")
    ap.add_argument("--cave", type=lambda s: int(s, 0), default=0x40BA0000)
    ap.add_argument("--limit", type=lambda s: int(s, 0), default=0x40BC0000)
    ap.add_argument("--entry", default="z8_probe_entry")
    ap.add_argument("--bin", required=True)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()

    raw = pathlib.Path(args.object).read_bytes()
    result = link(raw, args.cave, args.limit, args.entry)
    out = pathlib.Path(args.bin)
    out.write_bytes(result["bin"])
    report = {
        "schema": "z8-probe-stage4b-link/v1",
        "object": str(args.object),
        "object_sha256": hashlib.sha256(raw).hexdigest(),
        "base": hex(result["base"]),
        "limit": hex(result["limit"]),
        "size": result["size"],
        "sha256": hashlib.sha256(result["bin"]).hexdigest(),
        "sections": [dict(s, va=hex(s["va"])) for s in result["sections"]],
        "symbols": {k: {"va": hex(v["va"]), "size": v["size"],
                        "absolute": v["absolute"]}
                    for k, v in sorted(result["symbols"].items())},
        "relocations": [
            {k: (hex(v) if k in ("va", "resolved", "before", "after") else v)
             for k, v in r.items()} for r in result["relocations"]
        ],
        "undef": result["undef"],
    }
    pathlib.Path(args.json).write_text(json.dumps(report, indent=2) + "\n",
                                       encoding="utf-8")
    print(json.dumps({
        "size": result["size"],
        "sha256": report["sha256"],
        "entry": report["symbols"].get(args.entry),
        "sections": report["sections"],
        "relocations": len(report["relocations"]),
        "undef": report["undef"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except LinkError as exc:
        print("link error:", exc, file=sys.stderr)
        raise SystemExit(1)
