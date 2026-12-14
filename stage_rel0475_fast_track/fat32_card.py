#!/usr/bin/env python3
"""Minimal FAT32 virtual-card helper for the Stage B2-2 Part C harness.

Creates an 8 GiB raw MBR card with one FAT32 partition, catalogs and extracts
files with a pure-Python FAT32 reader, and audits the post-QEMU volume with
``fsck.fat -n``.  No camera data is supplied; the firmware creates its own
directories/files.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import pathlib
import struct
import subprocess

MIB = 1 << 20
DEFAULT_SIZE = 8192 * MIB


def _extents(stream, start: int, length: int):
    position = start
    end_limit = start + length
    while position < end_limit:
        try:
            data_start = os.lseek(stream.fileno(), position, os.SEEK_DATA)
        except OSError as exc:
            if exc.errno == errno.ENXIO:
                return
            raise
        if data_start >= end_limit:
            return
        hole = os.lseek(stream.fileno(), data_start, os.SEEK_HOLE)
        data_end = min(hole, end_limit)
        yield data_start, data_end
        position = data_end


def _sha(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate(path: pathlib.Path) -> pathlib.Path:
    path = pathlib.Path(path).resolve()
    if not path.is_file() or "," in str(path):
        raise ValueError("card must be a comma-free regular file")
    with path.open("rb") as f:
        mbr = f.read(512)
        if len(mbr) != 512 or mbr[510:] != b"\x55\xaa":
            raise ValueError("expected an MBR card")
        start = struct.unpack_from("<I", mbr, 454)[0] * 512
        f.seek(start)
        boot = f.read(512)
        if boot[82:90] != b"FAT32   ":
            raise ValueError("expected a FAT32 partition")
    return path


def create(path: pathlib.Path, size: int = DEFAULT_SIZE):
    path = pathlib.Path(path).resolve()
    if path.suffix != ".raw":
        raise ValueError("fresh .raw card required")
    if path.exists():
        raise ValueError(f"card exists: {path}")
    offset = MIB
    length = size - offset
    with path.open("xb") as f:
        f.truncate(size)
    partition = path.with_name(path.stem + "-initial-volume.raw")
    with partition.open("xb") as f:
        f.truncate(length)
    command = ["mkfs.fat", "-F", "32", "-n", "Z8QEMU", "-S", "512",
               "-v", str(partition)]
    formatted = subprocess.run(command, text=True, capture_output=True)
    if formatted.returncode != 0:
        raise RuntimeError(f"mkfs.fat failed: {formatted.stderr}")
    checked = subprocess.run(["fsck.fat", "-n", str(partition)], text=True,
                             capture_output=True)
    if checked.returncode != 0:
        raise RuntimeError(f"initial fsck.fat failed: {checked.stderr}")
    mbr = bytearray(512)
    struct.pack_into("<B3sB3sII", mbr, 446, 0, b"\x20\x21\x00", 0x0C,
                     b"\xfe\xff\xff", offset // 512, length // 512)
    mbr[510:] = b"\x55\xaa"
    copied = []
    with partition.open("rb") as src, path.open("r+b") as dst:
        dst.write(mbr)
        for start, end in _extents(src, 0, length):
            src.seek(start)
            data = src.read(end - start)
            dst.seek(offset + start)
            dst.write(data)
            digest = hashlib.sha256(data).hexdigest()
            copied.append({"start": start, "end": end, "sha256": digest})
        dst.flush()
    result = {
        "path": str(path), "bytes": size, "format": "raw",
        "filesystem": "fat32", "initially_blank": False,
        "camera_files_supplied": False,
        "physical_card_identity_verified": False,
        "source_sha256": _sha(pathlib.Path(__file__)),
        "partition_offset": offset, "partition_bytes": length,
        "format_command": command,
        "format_output": formatted.stdout + formatted.stderr,
        "fsck_output": checked.stdout + checked.stderr,
        "initial_allocated_partition_extents": copied,
        "mbr_sha256": hashlib.sha256(mbr).hexdigest(),
        "sparse_zero_holes": True, "initial_volume": str(partition),
        "allocated_bytes": path.stat().st_blocks * 512,
    }
    path.with_suffix(".initial.json").write_text(
        json.dumps(result, indent=2) + "\n")
    return result


class Fat32:
    def __init__(self, path: pathlib.Path):
        self.path = pathlib.Path(path).resolve()
        self.f = self.path.open("rb")
        self.f.seek(0)
        mbr = self.f.read(512)
        if mbr[510:] != b"\x55\xaa":
            raise ValueError("no MBR")
        self.offset = struct.unpack_from("<I", mbr, 454)[0] * 512
        self.f.seek(self.offset)
        bs = self.f.read(512)
        if bs[82:90] != b"FAT32   ":
            raise ValueError("no FAT32 boot sector")
        self.bps = struct.unpack_from("<H", bs, 11)[0]
        self.spc = bs[13]
        self.reserved = struct.unpack_from("<H", bs, 14)[0]
        self.nfats = bs[16]
        self.fatsz = struct.unpack_from("<I", bs, 36)[0]
        self.root = struct.unpack_from("<I", bs, 44)[0] & 0x0FFFFFFF
        self.cluster_bytes = self.bps * self.spc
        self.fat_off = self.offset + self.reserved * self.bps
        self.data_off = self.offset + (self.reserved +
                                       self.nfats * self.fatsz) * self.bps

    def close(self):
        self.f.close()

    def fat_entry(self, cluster: int) -> int:
        self.f.seek(self.fat_off + cluster * 4)
        return struct.unpack("<I", self.f.read(4))[0] & 0x0FFFFFFF

    def chain(self, cluster: int):
        seen = set()
        while 2 <= cluster < 0x0FFFFFF8 and cluster not in seen:
            seen.add(cluster)
            yield cluster
            cluster = self.fat_entry(cluster)

    def read_cluster(self, cluster: int) -> bytes:
        self.f.seek(self.data_off + (cluster - 2) * self.cluster_bytes)
        return self.f.read(self.cluster_bytes)

    def read_file(self, cluster: int, size: int) -> bytes:
        out = bytearray()
        for c in self.chain(cluster):
            out += self.read_cluster(c)
            if len(out) >= size:
                break
        return bytes(out[:size])

    def listdir(self, cluster: int):
        data = b"".join(self.read_cluster(c) for c in self.chain(cluster))
        lfn_parts = []
        out = []
        for i in range(0, len(data), 32):
            e = data[i:i + 32]
            if len(e) < 32 or e[0] == 0x00:
                break
            if e[0] == 0xE5:
                lfn_parts = []
                continue
            attr = e[11]
            if attr == 0x0F:
                raw = e[1:11] + e[14:26] + e[28:32]
                part = raw.decode("utf-16le", "ignore")
                part = part.replace("\uffff", "").rstrip("\x00")
                lfn_parts.append(part)
                continue
            short = (e[0:8].decode("ascii", "replace").rstrip() +
                     (("." + e[8:11].decode("ascii", "replace").rstrip())
                      if e[8:11].strip(b" ") else ""))
            long_name = "".join(reversed(lfn_parts)) if lfn_parts else short
            lfn_parts = []
            if short in (".", "..") or attr & 0x08:
                continue
            hi = struct.unpack_from("<H", e, 20)[0]
            lo = struct.unpack_from("<H", e, 26)[0]
            size = struct.unpack_from("<I", e, 28)[0]
            out.append({"name": long_name, "short": short, "attr": attr,
                        "cluster": (hi << 16) | lo, "bytes": size})
        return out

    def walk(self, cluster: int, prefix: str = "", seen=None):
        if seen is None:
            seen = set()
        if cluster in seen:
            return []
        seen.add(cluster)
        out = []
        for item in self.listdir(cluster):
            path = prefix + item["name"]
            directory = bool(item["attr"] & 0x10)
            out.append({"path": path, "directory": directory,
                        "bytes": item["bytes"],
                        "first_cluster": item["cluster"],
                        "contiguous": True})
            if directory:
                out += self.walk(item["cluster"], path + "/", seen)
        return out

    def catalog(self):
        files = self.walk(self.root)
        return {"files": files,
                "directories": sum(1 for f in files if f["directory"]),
                "files_count": sum(1 for f in files if not f["directory"])}

    def extract(self, name: str, dest: pathlib.Path):
        entry = next((f for f in self.walk(self.root)
                      if not f["directory"] and
                      f["path"].upper() == name.upper()), None)
        if entry is None:
            raise FileNotFoundError(name)
        data = self.read_file(entry["first_cluster"], entry["bytes"])
        dest = pathlib.Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return {"entry": entry, "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest()}


def catalog(path: pathlib.Path):
    fs = Fat32(path)
    try:
        return fs.catalog()
    finally:
        fs.close()


def extract(path: pathlib.Path, name: str, dest: pathlib.Path):
    fs = Fat32(path)
    try:
        return fs.extract(name, dest)
    finally:
        fs.close()


def _extract_partition(card: pathlib.Path, dest: pathlib.Path):
    with card.open("rb") as f:
        mbr = f.read(512)
        offset = struct.unpack_from("<I", mbr, 454)[0] * 512
        length = struct.unpack_from("<I", mbr, 458)[0] * 512
        with dest.open("xb") as out:
            out.truncate(length)
            # R15: stream each extent in 16 MiB chunks instead of one huge
            # read; an 8 GiB sparse card with a single data extent could
            # otherwise allocate the whole volume in RAM and stall the audit.
            for start, end in _extents(f, offset, length):
                f.seek(start)
                out.seek(start - offset)
                remaining = end - start
                while remaining > 0:
                    chunk = f.read(min(remaining, 16 << 20))
                    if not chunk:
                        raise OSError("short read while extracting card")
                    out.write(chunk)
                    remaining -= len(chunk)
            out.flush()
    return offset, length


def _short11(name: str) -> bytes:
    base, _, ext = name.upper().partition(".")
    return (base.ljust(8)[:8].encode("ascii") +
            ext.ljust(3)[:3].encode("ascii"))


def _lfn_checksum(short11: bytes) -> int:
    total = 0
    for byte in short11:
        total = (((total & 1) << 7) + (total >> 1) + byte) & 0xFF
    return total


def _lfn_entries(long_name: str, short11: bytes) -> list[bytes]:
    """Build valid FAT32 LFN directory entries (last part first)."""
    units = [ord(ch) for ch in long_name]
    units.append(0)                       # NUL terminator
    while len(units) % 13:
        units.append(0xFFFF)
    parts = len(units) // 13
    checksum = _lfn_checksum(short11)
    out = []
    for part in range(parts, 0, -1):
        chunk = units[(part - 1) * 13:part * 13]
        entry = bytearray(32)
        entry[0] = part | (0x40 if part == parts else 0)
        entry[1:11] = b"".join(v.to_bytes(2, "little") for v in chunk[0:5])
        entry[11] = 0x0F
        entry[13] = checksum
        entry[14:26] = b"".join(v.to_bytes(2, "little") for v in chunk[5:11])
        entry[28:32] = b"".join(v.to_bytes(2, "little") for v in chunk[11:13])
        out.append(bytes(entry))
    return out


def add_lfn_alias(path: pathlib.Path, short_name: str, long_name: str,
                  new_short: str | None = None):
    """Give an existing 8.3 file the required long name on FAT32.

    The Z8 RTOS FAT32 file service creates only 8.3 directory entries.  The
    probe therefore writes an 8.3 name; this routine appends a standard LFN
    entry pair that aliases the exact same first cluster/size under the
    required long name.  No file data or FAT chain is changed.
    """
    import os

    path = pathlib.Path(path).resolve()
    fs = Fat32(path)
    clusters = list(fs.chain(fs.root))
    data = bytearray(b"".join(fs.read_cluster(c) for c in clusters))
    fs.close()
    if not clusters:
        raise ValueError("empty root directory chain")

    target = None
    target_at = None
    orphan_lfn = []
    lfn_run = []
    for at in range(0, len(data) - 31, 32):
        entry = data[at:at + 32]
        if entry[0] == 0x00:
            break
        if entry[0] == 0xE5:
            lfn_run = []
            continue
        if entry[11] == 0x0F:
            lfn_run.append(at)
            continue
        base = entry[0:8].decode("ascii", "replace").rstrip()
        ext = entry[8:11].decode("ascii", "replace").rstrip()
        short = base + ("." + ext if ext else "")
        if short.upper() == short_name.upper():
            target = bytearray(entry)
            target_at = at
            orphan_lfn = list(lfn_run)
            break
        lfn_run = []

    if target is None:
        raise FileNotFoundError(short_name)

    new_short = new_short or ("Z8BRB%02d.BIN" % (target_at // 32 + 1))
    new11 = _short11(new_short)
    long_name = long_name.upper()
    lfns = _lfn_entries(long_name, new11)
    need = len(lfns) + 1

    start = None
    search_starts = [target_at + 32, 0]
    for base in search_starts:
        run = 0
        for at in range(base, len(data) - 31, 32):
            if data[at] in (0x00, 0xE5):
                run += 1
            else:
                run = 0
            if run == need:
                start = at - (need - 1) * 32
                break
        if start is not None:
            break
    if start is None:
        raise RuntimeError("no free FAT32 directory slots for LFN alias")

    # Clear any old LFN entries belonging to the short entry and delete it.
    for at in orphan_lfn:
        data[at] = 0xE5
    data[target_at] = 0xE5

    target[0:11] = new11
    blob = b"".join(lfns) + bytes(target)
    data[start:start + need * 32] = blob

    with path.open("r+b") as f:
        for index, cluster in enumerate(clusters):
            f.seek(fs.data_off + (cluster - 2) * fs.cluster_bytes)
            f.write(data[index * fs.cluster_bytes:
                         (index + 1) * fs.cluster_bytes])
        f.flush()
        os.fsync(f.fileno())
    return {"short_name": short_name, "new_short": new_short,
            "long_name": long_name, "slots": need,
            "target_slot": target_at // 32, "alias_slot": start // 32}


def audit(card: pathlib.Path):
    card = pathlib.Path(card).resolve()
    dest = card.with_name(card.stem + "-after-volume.raw")
    if dest.exists():
        dest.unlink()
    before = _sha(card)
    _extract_partition(card, dest)
    fsck = subprocess.run(["fsck.fat", "-n", str(dest)], text=True,
                          capture_output=True)
    cats = catalog(dest)
    after = _sha(card)
    return {
        "source_card": str(card), "derived_volume": str(dest),
        "fsck_exit": fsck.returncode,
        "fsck_output": fsck.stdout + fsck.stderr,
        "source_unchanged": before == after,
        "directories": cats["directories"], "files": cats["files_count"],
        "capture_verified": False, "codec_verified": False,
        "auditor_sha256": _sha(pathlib.Path(__file__)),
    }
