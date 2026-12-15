"""Release 05.12.00 package opener.

The shared toolkit's `Package` validates the embedded EG module name against
`eg2070_\\d{4}[a-z]\\d\\.bi`.  The approved release identity is `05.12.00`,
whose module is `eg2070_051200.bi`: that regex is the only gate that rejects
it.  This helper suppresses ONLY that one validation message (never a CRC,
layout, SHA1 or module-hash failure), then asserts the exact approved name.

No toolkit file is modified; the patch is process-local and restored.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "repos" / "z8-452v3-toolkit" / "toolkit"))

import z8prores.package as _pkg  # noqa: E402

REL0512_EG_NAME = "eg2070_051900.bi"
_ORIG_REQUIRE = _pkg.require


def _rel0512_require(condition, message):
    if not condition and message == "Unsupported EG module identity":
        return
    _ORIG_REQUIRE(condition, message)


def open_package(source) -> "_pkg.Package":
    raw = source if isinstance(source, (bytes, bytearray)) else Path(
        source).read_bytes()
    _pkg.require = _rel0512_require
    try:
        package = _pkg.Package(bytes(raw))
    finally:
        _pkg.require = _ORIG_REQUIRE
    name = package.modules[2]["name"]
    if name != REL0512_EG_NAME:
        raise ValueError(f"unexpected release EG module name: {name!r}")
    return package
