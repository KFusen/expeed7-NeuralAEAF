#!/usr/bin/env python3
"""
qdata_codec.py -- lossless parser / serializer for Nikon Z8 "XM6NeuPro"
(``qdata``) declarative CDNN graph blobs, plus a clean builder.

Design goals
------------
* Byte-exact round-trip for every stock blob (header + metadata + weights are
  preserved verbatim; the metadata is additionally field-tokenised so the
  round-trip is proven at the field level, not just by copying bytes).
* **Full-layer** weight mapping.  The weights payload is a chain of
  mini-containers ("sections"): the main 0x2C0-prologue section plus one
  continuation section per ``5A A5 A5 5A`` header.  Every conv layer is
  individually parsed with exact ``(weight_off, weight_bytes, C_in, C_out,
  k_sem, k_store, qparam0_off, qparam1_off, shift_off, bias_off, aux_off,
  aux2_off, block_off)``.  The tiling is total: 0 unparsed payload bytes.
* Explicit ``proven`` vs ``inferred`` bookkeeping on every decoded field so
  callers can tell measured facts from hypotheses.  See QDATA_SCHEMA.md.

Container layout (proven, see QDATA_SCHEMA.md [A])
--------------------------------------------------
    0x00  u32   magic_version = 9
    0x04  12 B  "XM6NeuPro\\0\\0\\0"
    0x10  48 B  reserved (zero in all stock blobs)
    0x40  u32   meta_size
    0x44  u32   weights_size
    0x48  u32   format revision (2)
    0x4C  u32   build year (2022)
    0x50  ...   metadata   (meta_size bytes)
    ...         weights    (weights_size bytes)

Weights section layout (proven)
-------------------------------
    section 0 (base 0):
        +0x00..+0x3B  mini-header
        +0x3C         u32 magic 0x5AA5A55A
        +0x40..+0x4F  four u32 (0, 0x10, 0, 0)
        +0x50         8 x 11-u32 weight records, stride 0x2C
        +0x1B0..+0x2BF  34 x (block, block+0x50) tile table
        +0x2C0..      payload
    section 1 (base 0x3E3C0 for both stock blobs):
        same shape, 4 records, 4 tile-table pairs
    section 2 (base 0xC1600 VEH / 0xC1A40 ANI):
        same shape, 3 records (VEH) / 4 records (ANI)

Each 11-u32 record:
    off0 weight start            off1 qparam0 start (= weight end)
    off2 qparam1 start           off3 shift start
    off4 bias start              off5 aux start
    off6 0 sentinel              off7 aux2 start
    off8 tile-descriptor block   off9 block count
    off10 offset of the pair in the tile table

Weight tensor layout -- **silicon-verified** (see QDATA_SCHEMA.md §5)
--------------------------------------------------------------------
The initial ``rev2(O%4)`` / ``I%8`` guess for the 1x1 heads and the
``(O//8, I, ky, O%8, kx)`` guess for the 3x3 body were both wrong.  The exact
hardware layouts are:

* **1x1 heads** (``layer13``, ``layer19`` VEH, ``layer20`` ANI):
  ``(C_out_pad//4, C_in//4, 4, 4)``, unpacked with
  ``raw.reshape(O//4, I//4, 4, 4).transpose(0, 2, 1, 3).reshape(O, I)``.
* **dense 3x3** (``k_store == 3``): an inner ``(o_half, 4)`` tile.
  ``layer6-conv`` uses ``o_half = 8``:
  ``(O//8, I//4, 3, 3, 8, 4)``; every other stock 3x3 conv uses
  ``o_half = 4``: ``(O//4, I//4, 3, 3, 4, 4)``.  Both transpose as
  ``(0, 4, 1, 5, 2, 3)``.
* **stride-2 4x4** (``k_store == 4``): ``(O//8, I, 4, 8, 4)`` transposed
  ``(0, 3, 1, 2, 4)``.  The semantic 3x3 -> 4x4 map is the 2x2 quadrant
  stencil ``ky=(r//2)*2+(c//2)``, ``kx=(r%2)*2+(c%2)``, i.e. flat cells
  ``(0,1,4,2,3,6,8,9,12)`` with structural zeros at
  ``{5,7,10,11,13,14,15}``.

Synthetic builder graphs whose ``C_in``/``C_out_pad`` are not multiples of 4
fall back cleanly to :func:`_tiled_index`.
"""

from __future__ import annotations

import hashlib
import math
import re
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "QDataModel", "Header", "ConvDesc", "InputDesc", "StrToken", "Tensor",
    "GraphLayer", "WeightRecord", "MiniSection", "QParams",
    "parse_qdata", "serialize_qdata", "summarize_qdata", "build_custom_qdata",
    "unpack_conv_weights", "pack_conv_weights", "unpack_1x1", "pack_1x1",
    "encode_qparams", "decode_qparams", "qparam_lane_sizes",
    "read_qparam_lanes", "logical_qparams", "compute_safe_clips",
    "extract_s_acc", "extract_s_out", "apply_eo_unpack", "apply_eo_pack",
    "eo_permutation",
    "QDataError", "MAGIC", "MAGIC_STR", "HEADER_SIZE", "PROLOGUE_SIZE",
    "TENSOR_MAGIC", "SECTION_MAGIC", "TILE_O", "STENCIL_4x4", "PAD_4x4",
    "QP_AUX", "QP_SHIFT", "EO_LAYERS", "DATA_INPUT_SCALE",
]


# --------------------------------------------------------------------------
# constants
# --------------------------------------------------------------------------
HEADER_SIZE = 0x40
META_OFF = 0x40
PROLOGUE_SIZE = 0x2C0
MAGIC_STR = b"XM6NeuPro"
MAGIC = b"\x09\x00\x00\x00" + MAGIC_STR + b"\x00\x00\x00"
TENSOR_MAGIC = b"\x5a\xa5\xa5\x5a"
SECTION_MAGIC = 0x5AA5A55A

# Observed conv-descriptor prelude (22 bytes, ending with the u32 name length).
_CONV_PRELUDE = bytes.fromhex("2a0002010400000005000000010000002500")

# Output-channel tile of the legacy/fallback C-tiled layout.
TILE_O = 8

# Flat indices (kx + 4*ky) of the nine semantic 3x3 weights inside the 16-cell
# k_store=4 slot, in *row-major 3x3 order*.  This is the 2x2-quadrant stencil
# ky=(r//2)*2+(c//2), kx=(r%2)*2+(c%2).  The 7 complement indices are the
# structural padding.
STENCIL_4x4 = (0, 1, 4, 2, 3, 6, 8, 9, 12)
PAD_4x4 = (5, 7, 10, 11, 13, 14, 15)

# Even/odd dual-cluster channel interleave.  Both the weight O axis and all six
# qparam lanes of these layers are stored in even/odd order on BOTH stock and
# optimized blobs; the DMA de-interleaves the output in SRAM, so consumers
# always see logical 0..C_out-1.
EO_LAYERS = frozenset({"layer2-conv", "layer4-conv", "layer6-conv"})

# Silicon input contract: data+0x3F is the float32 reciprocal of the int16
# domain scale.  The real camera delivers planar YUV 4:2:0, converted to BGR
# in [0,1] and quantized as round(x_bgr * 32768/1.01).
DATA_INPUT_SCALE = 1.01 / 32768.0

# True CEVA NeuPro-S 6-lane quantization semantics.
QP_SHIFT = 15          # shift lane (u8): post-bias shift, 13..17 in stock
QP_AUX = 0x0E          # aux lane (u8): post_scale_shift_base == 14
QP_SCALE_MIN = 16384   # u16 Scale lane (off4), stock 16384..32767
QP_SCALE_MAX = 32767
QP_A2_MIN = -3         # aux2 lane (i1): a2 in {-3,-2,-1,0} in stock
QP_A2_MAX = 0
QP_Q1_SCALE = 1 << 29  # legacy helper only (old m encoding)
QP_Q0_SCALE = 1 << 31  # legacy helper only (old b_out encoding)
QP_BIAS_MIN = QP_SCALE_MIN
QP_BIAS_MAX = QP_SCALE_MAX


# Spatial stride rule: the 4x4-stored layers are the stride-2 convs (their
# 9-of-16 stencil is the 2x2 phase decomposition of a 3x3 kernel).  Layer 8
# and layer 16 are 2x2/2 maxpools.  This reproduces 384x256 -> 24x16 (head 1)
# and 12x8 (head 2).  See QDATA_SCHEMA.md §2.7.
STRIDE2_LAYERS = frozenset({1, 2, 4})
POOL2_LAYERS = frozenset({8, 16})

_LAYER_RE = re.compile(r"^layer(\d+)-(bn|scale|act|conv|maxpool|route|dropout|shortcut)")


class QDataError(ValueError):
    """Raised when a blob is not a structurally valid XM6NeuPro container."""


# --------------------------------------------------------------------------
# data model
# --------------------------------------------------------------------------
@dataclass
class Header:
    raw: bytes
    magic_version: int
    meta_size: int
    weights_size: int
    revision: int
    year: int

    @property
    def total_size(self) -> int:
        return HEADER_SIZE + self.meta_size + self.weights_size


@dataclass
class StrToken:
    off: int          # offset of the u32 length field, relative to metadata
    text: str
    size: int         # total encoded size (4 + len(text) + 1)


@dataclass
class Segment:
    kind: str         # 'raw' | 'str'
    data: bytes = b""
    text: str = ""
    off: int = 0


@dataclass
class ConvDesc:
    name: str
    off: int                    # offset of the 0x2A prelude, metadata-relative
    name_off: int               # offset of the first name byte
    body_off: int               # offset just past the NUL of the name
    body: bytes                 # raw descriptor body (from body_off)
    c_out: int                  # [A] u32 at body+0x22
    c_out_pad: int              # [A] channel tile actually stored
    scale_count: int            # [A] u32 at body+0x9D for regular layout
    scale_off: int              # [A] first scale float
    scale: List[float]          # [A] float32 per-channel scales
    k_sem: int                  # [A] semantic kernel (3 for conv, 1 for heads)
    k_store: int                # [A] storage kernel (4 padded, 3 dense, 1 1x1)
    stride: int = 1             # [B] 2 for the 4x4 phase layers
    sh: int = 1                 # alias kept for compatibility
    sw: int = 1
    ph: int = 1
    pw: int = 1
    layout: str = "regular"     # 'regular' | 'head'
    tail: bytes = b""
    weight_index: Optional[int] = None
    c_in: int = 0
    spatial_out: Tuple[int, int] = (0, 0)   # (W,H)
    # -- silicon scale contract (populated by parse_qdata) ---------------
    # ``s_acc`` is the int32 accumulator scale, stored at body+0xA1 for the
    # regular layout and in ``tail`` for the inline (head) layout.  ``s_out``
    # is the activation/logit scale: body+0x3A for the inline layout and
    # s_acc * 2^(shift+14+a2) / Scale for the regular layout.
    s_acc: Optional[np.ndarray] = None
    s_out: Optional[np.ndarray] = None
    qparams: Optional["QParams"] = None
    eo: bool = False

    def __post_init__(self) -> None:
        self.sh = self.stride
        self.sw = self.stride

    @property
    def kh(self) -> int:
        return self.k_sem

    @property
    def kw(self) -> int:
        return self.k_sem


@dataclass
class InputDesc:
    name: str
    off: int                    # offset of the u32 length field
    width: int                  # [A] u32 at off+0x4A
    height: int                 # [A] u32 at off+0x4E
    channels: int               # [B] u32 at off+0x48 (1 for YUV planes)
    mirror_w: int               # [A] u16 at off+0x60 (== width)
    raw: bytes = b""


@dataclass
class WeightRecord:
    index: int
    off: int                    # offset of the 11-u32 record in the prologue
    offsets: List[int]          # 11 raw u32 values
    block_off: int
    block_layer: int
    block_count: int
    start: int                  # == offsets[0]
    end: int                    # next record start / weights_size
    weight_start: int
    weight_bytes: int
    section: int = 0
    name: str = ""
    c_out: int = 0
    c_out_pad: int = 0
    c_in: int = 0
    k_sem: int = 0
    k: int = 0                  # storage kernel
    storage_k: int = 0
    padded: bool = False
    channel_padded: bool = False
    exact: bool = False
    qparam0_off: int = 0
    qparam1_off: int = 0
    shift_off: int = 0
    bias_off: int = 0
    aux_off: int = 0
    aux2_off: int = 0


@dataclass
class Tensor:
    kind: str
    start: int
    end: int
    layer: Optional[str] = None
    dtype: str = "u8"
    elements: int = 0
    detail: str = ""

    @property
    def size(self) -> int:
        return self.end - self.start


@dataclass
class GraphLayer:
    idx: int
    name: str
    kind: str                   # conv | bn | scale | act | maxpool | route | input
    in_shape: Optional[Tuple[int, int, int]] = None   # (C,H,W)
    out_shape: Optional[Tuple[int, int, int]] = None
    k: Optional[int] = None
    s: Optional[int] = None
    p: Optional[int] = None
    weight_off: Optional[int] = None
    weight_bytes: Optional[int] = None
    scale_count: Optional[int] = None
    proven: Tuple[str, ...] = ()
    inferred: Tuple[str, ...] = ()


@dataclass
class MiniSection:
    """One XM6NeuPro mini-container inside the weights payload."""
    index: int
    base: int
    magic_off: int
    end: int
    n_records: int
    record_table_start: int
    record_table_end: int
    block_table_start: int
    block_table_end: int
    payload_start: int
    records: List[WeightRecord] = field(default_factory=list)
    name: str = ""


@dataclass
class QDataModel:
    raw: bytes
    header: Header
    meta_raw: bytes
    weights_raw: bytes
    segments: List[Segment]
    strings: List[StrToken]
    convs: List[ConvDesc]
    input_desc: Optional[InputDesc]
    weight_records: List[WeightRecord]
    tensor_list: List[Tensor]
    layers: List[GraphLayer]
    sections: List[MiniSection] = field(default_factory=list)
    builder: bool = False
    notes: List[str] = field(default_factory=list)

    # -- convenience ------------------------------------------------------
    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.raw).hexdigest()

    @property
    def tensors(self) -> List[Tensor]:
        return self.tensor_list

    def conv_by_name(self, name: str) -> Optional[ConvDesc]:
        for c in self.convs:
            if c.name == name:
                return c
        return None

    def record_by_name(self, name: str) -> Optional[WeightRecord]:
        for r in self.weight_records:
            if r.name == name:
                return r
        return None

    def tensor_bytes(self, t: Tensor) -> bytes:
        return self.weights_raw[t.start:t.end]


# --------------------------------------------------------------------------
# low level helpers
# --------------------------------------------------------------------------
def _u32(b: bytes, off: int) -> int:
    return struct.unpack_from("<I", b, off)[0]


def _u16(b: bytes, off: int) -> int:
    return struct.unpack_from("<H", b, off)[0]


def _f32(b: bytes, off: int) -> float:
    return struct.unpack_from("<f", b, off)[0]


def _is_plausible_string(meta: bytes, i: int) -> Optional[Tuple[int, str]]:
    """Return (encoded_size, text) if a length-prefixed name starts at *i*."""
    if i + 4 > len(meta):
        return None
    l = _u32(meta, i)
    if l < 2 or l > 255:
        return None
    if i + 4 + l > len(meta):
        return None
    s = meta[i + 4:i + 4 + l]
    if s[-1] != 0:
        return None
    body = s[:-1]
    if not body:
        return None
    # names are printable ASCII; reject NUL/interior control bytes
    if any(c < 0x20 or c > 0x7E for c in body):
        return None
    return 4 + l, body.decode("ascii")


def tokenize_metadata(meta: bytes) -> Tuple[List[Segment], List[StrToken]]:
    """Deterministically tile metadata into raw runs and names.

    The rule is simple and self-inverse: a name is a u32 length L in [2,255]
    followed by L bytes whose last byte is NUL and whose first L-1 bytes are
    printable ASCII.  Everything else is an opaque raw run.  The concatenation
    of the returned segments reproduces *meta* exactly.
    """
    segs: List[Segment] = []
    toks: List[StrToken] = []
    i = 0
    last = 0
    n = len(meta)
    while i < n:
        got = _is_plausible_string(meta, i)
        if got is not None:
            size, text = got
            if i > last:
                segs.append(Segment("raw", data=meta[last:i], off=last))
            segs.append(Segment("str", text=text, off=i))
            toks.append(StrToken(off=i, text=text, size=size))
            i += size
            last = i
        else:
            i += 1
    if last < n:
        segs.append(Segment("raw", data=meta[last:], off=last))
    return segs, toks


def segments_to_bytes(segs: Iterable[Segment]) -> bytes:
    out = bytearray()
    for s in segs:
        if s.kind == "raw":
            out += s.data
        else:
            enc = s.text.encode("ascii")
            out += struct.pack("<I", len(enc) + 1) + enc + b"\x00"
    return bytes(out)


# --------------------------------------------------------------------------
# metadata semantic decoders
# --------------------------------------------------------------------------
def _parse_conv_descriptors(meta: bytes) -> List[ConvDesc]:
    out: List[ConvDesc] = []
    start = 0
    while True:
        p = meta.find(_CONV_PRELUDE, start)
        if p < 0:
            break
        start = p + 1
        name_len = _u32(meta, p + 18)
        name_off = p + 22
        if name_len < 2 or name_off + name_len > len(meta):
            continue
        raw_name = meta[name_off:name_off + name_len]
        if raw_name[-1] != 0:
            continue
        try:
            name = raw_name[:-1].decode("ascii")
        except UnicodeDecodeError:
            continue
        if not name.startswith("layer"):
            continue
        body = name_off + name_len
        if body + 0x30 > len(meta):
            continue
        c_out = _u32(meta, body + 0x22)
        if not (0 < c_out <= 4096):
            continue
        head = meta[body + 0x1E] == 1 and meta[body + 0x1F] == 1
        layout = "head" if head else "regular"
        if head:
            # Three descriptors (layer9 / layer13 / layer19/20) interleave the
            # float array right after the fixed 0x3A-byte prefix; the count is
            # C_out (there is no u32 count word).
            scale_off = body + 0x3A
            scale_count = c_out
        else:
            scale_count = _u32(meta, body + 0x9D)
            scale_off = body + 0xA1
            if not (0 < scale_count <= 4096) or scale_count > c_out * 4:
                scale_count = c_out
                scale_off = body + 0xA1
        scale = []
        if scale_off + 4 * scale_count <= len(meta):
            scale = [_f32(meta, scale_off + 4 * i) for i in range(scale_count)]
        # Regular layout stores the semantic kernel at body+0x41/0x42 and the
        # (stride_h, stride_w) u32 pair at body+0x4B/+0x4F.  This is *not* the
        # storage kernel: the stride-2 3x3 convs are stored in a 4x4 phase slot.
        # Inline-scale layouts put float data at +0x41, so stride there is 1.
        kh = meta[body + 0x41] if not head and meta[body + 0x41] else 3
        kw = meta[body + 0x42] if not head and meta[body + 0x42] else kh
        stride = 1
        if not head and body + 0x53 <= len(meta):
            sh = _u32(meta, body + 0x4B)
            sw = _u32(meta, body + 0x4F)
            if sh == sw and sh in (1, 2):
                stride = sh
        out.append(ConvDesc(
            name=name, off=p, name_off=name_off, body_off=body,
            body=meta[body:body + 0xA8],
            c_out=c_out, c_out_pad=c_out, scale_count=scale_count,
            scale_off=scale_off, scale=scale, k_sem=kh, k_store=kh,
            stride=stride, layout=layout,
        ))
        out[-1]._meta = meta
    # attach tails: bytes from end of each descriptor to the next prelude
    for i, c in enumerate(out):
        nxt = out[i + 1].off if i + 1 < len(out) else len(meta)
        arr_end = c.scale_off + 4 * c.scale_count
        c.tail = meta[arr_end:nxt]
    return out


def _parse_input_descriptor(meta: bytes, toks: List[StrToken],
                            convs: List[ConvDesc]) -> Optional[InputDesc]:
    """Find the ``data`` blob descriptor that carries the input W/H.

    Proven: for the stock vehicle blob the name token sits at meta+0x10C6 and
    W/H are u32 at +0x4A/+0x4E, with a u16 mirror of W at +0x60.  We validate
    the mirror before accepting so a random ``data`` token cannot match.
    """
    best: Optional[InputDesc] = None
    for t in toks:
        if t.text != "data":
            continue
        p = t.off
        if p + 0x64 > len(meta):
            continue
        w = _u32(meta, p + 0x4A)
        h = _u32(meta, p + 0x4E)
        mw = _u16(meta, p + 0x60)
        if not (8 <= w <= 8192 and 8 <= h <= 8192):
            continue
        if mw != (w & 0xFFFF):
            continue
        # descriptor must end before the first conv descriptor
        end = convs[0].off if convs else len(meta)
        if p >= end:
            continue
        c = _u32(meta, p + 0x48) if p + 0x4C <= len(meta) else 1
        if not (0 < c <= 64):
            c = 3
        cand = InputDesc(name="data", off=p, width=w, height=h, channels=c,
                         mirror_w=mw, raw=meta[p:end])
        # prefer the descriptor immediately preceding the conv table
        if best is None or cand.off > best.off:
            best = cand
    return best


# --------------------------------------------------------------------------
# weights section: mini-container discovery
# --------------------------------------------------------------------------
def _valid_section_base(weights: bytes, base: int) -> bool:
    """Reject a bare ``5A A5 A5 5A`` hit that is not a real mini-container.

    A genuine continuation section has the fixed header
    ``+0x40=0, +0x44=0x10, +0x48=0, +0x4C=0``, a record count in ``1..32`` and
    a strictly increasing 11-u32 record table.  This prevents INT16 weight
    payloads that happen to contain the magic from being mistaken for a new
    section (a real hazard for freshly quantized weights).
    """
    if base < 0 or base + 0x50 > len(weights):
        return False
    if weights[base + 0x3C:base + 0x40] != TENSOR_MAGIC:
        return False
    if (_u32(weights, base + 0x40) != 0 or
            _u32(weights, base + 0x44) != 0x10 or
            _u32(weights, base + 0x48) != 0 or
            _u32(weights, base + 0x4C) != 0):
        return False
    n = _u32(weights, base + 0x08)
    if not (1 <= n <= 32):
        return False
    rt_end = base + 0x50 + 0x2C * n
    if rt_end > len(weights):
        return False
    prev = 0
    for k in range(n):
        vals = struct.unpack_from("<11I", weights, base + 0x50 + 0x2C * k)
        if vals[0] <= prev:
            return False
        if vals[1] <= vals[0]:
            return False
        if not (vals[0] < vals[2] < vals[3] < vals[4] <= vals[5] <= vals[7]):
            return False
        if vals[8] == 0 or vals[10] == 0:
            return False
        prev = vals[0]
    return True


def _find_sections(weights: bytes) -> List[MiniSection]:
    """Discover the main mini-container and every 0x5AA5A55A continuation."""
    magics = [i for i in range(0x100, len(weights) - 4)
              if weights[i:i + 4] == TENSOR_MAGIC]
    bases = [0] + [m - 0x3C for m in magics
                   if _valid_section_base(weights, m - 0x3C)]
    bases = sorted(set(b for b in bases if 0 <= b < len(weights) - 0x50))
    secs: List[MiniSection] = []
    for idx, base in enumerate(bases):
        end = bases[idx + 1] if idx + 1 < len(bases) else len(weights)
        if idx == 0:
            n = 8
            name = "main"
        else:
            n = _u32(weights, base + 0x08)
            if not (1 <= n <= 32):
                raise QDataError(f"section {idx} @0x{base:X}: bad record count {n}")
            name = f"cont{idx}"
        rt_start = base + 0x50
        rt_end = rt_start + 0x2C * n
        if rt_end > end:
            raise QDataError(f"section {idx}: record table overruns section")
        secs.append(MiniSection(
            index=idx, base=base, magic_off=base + 0x3C, end=end,
            n_records=n, record_table_start=rt_start, record_table_end=rt_end,
            block_table_start=rt_end, block_table_end=rt_end, payload_start=rt_end,
            name=name,
        ))
    return secs


# Parent (input) layer for each conv.  The file order is topological except
# that layer17 is fed by layer9 through layer15-route (proven by the exact
# C_in derived from the weight spans).
_PARENT = {1: None, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 9: 7,
           10: 9, 11: 10, 12: 11, 13: 12, 17: 9, 18: 17, 19: 18, 20: 19}
_INPUT_CHANNELS = 3


def _layer_number(name: str) -> int:
    m = re.match(r"layer(\d+)", name)
    return int(m.group(1)) if m else -1


def _align(n: int, a: int) -> int:
    return (n + a - 1) // a * a


# --------------------------------------------------------------------------
# true CEVA qparam lanes + silicon scale contract
# --------------------------------------------------------------------------
def eo_permutation(n: int) -> np.ndarray:
    """Even/odd dual-cluster permutation ``p_eo`` for ``n`` logical channels.

    ``p_eo[o]`` is the hardware index of logical channel ``o``.  ``n`` must be
    even (all three ``EO_LAYERS`` stock widths are 16/32/32).
    """
    if n % 2:
        raise QDataError(f"EO interleave requires an even channel count, got {n}")
    return np.arange(n, dtype=np.int64).reshape(n // 2, 2).T.ravel()


def apply_eo_unpack(arr: np.ndarray, c_out: Optional[int] = None) -> np.ndarray:
    """Hardware even/odd order -> logical ``0..C_out-1`` along axis 0."""
    a = np.asarray(arr)
    n = a.shape[0] if c_out is None else int(c_out)
    if n % 2 or n > a.shape[0]:
        return a
    p = eo_permutation(n)
    out = a.copy()
    out[:n] = a[p]
    return out


def apply_eo_pack(arr: np.ndarray, c_out: Optional[int] = None) -> np.ndarray:
    """Logical ``0..C_out-1`` -> hardware even/odd order along axis 0."""
    a = np.asarray(arr)
    n = a.shape[0] if c_out is None else int(c_out)
    if n % 2 or n > a.shape[0]:
        return a
    p = eo_permutation(n)
    out = a.copy()
    out[p] = a[:n]
    return out


def _read_lanes_raw(weights: bytes, rec: WeightRecord):
    """Return the six qparam lanes exactly as stored (hardware order)."""
    w = weights
    q0 = np.frombuffer(w, dtype="<i4",
                       count=(rec.qparam1_off - rec.qparam0_off) // 4,
                       offset=rec.qparam0_off).copy()
    q1 = np.frombuffer(w, dtype="<u4",
                       count=(rec.shift_off - rec.qparam1_off) // 4,
                       offset=rec.qparam1_off).copy()
    sh = np.frombuffer(w, dtype="u1", count=rec.bias_off - rec.shift_off,
                       offset=rec.shift_off).copy()
    bi = np.frombuffer(w, dtype="<u2",
                       count=(rec.aux_off - rec.bias_off) // 2,
                       offset=rec.bias_off).copy()
    au = np.frombuffer(w, dtype="u1", count=rec.aux2_off - rec.aux_off,
                       offset=rec.aux_off).copy()
    a2 = np.frombuffer(w, dtype="i1", count=rec.end - rec.aux2_off,
                       offset=rec.aux2_off).copy()
    return q0, q1, sh, bi, au, a2


def _m2c(v: int) -> int:
    """Interpret an unsigned 16-bit word as a signed int16."""
    v = int(v) & 0xFFFF
    return v - 0x10000 if v >= 0x8000 else v


def _qparams_from_lanes(lanes, c_out: int, eo: bool = False) -> "QParams":
    q0, q1, sh, bi, au, a2 = lanes
    q0 = np.asarray(q0, dtype=np.int64)
    q1 = np.asarray(q1, dtype=np.uint32)
    sh = np.asarray(sh, dtype=np.uint8)
    bi = np.asarray(bi, dtype=np.uint16)
    au = np.asarray(au, dtype=np.uint8)
    a2 = np.asarray(a2, dtype=np.int8)
    if eo:
        for arr in (q0, q1, sh, bi, au, a2):
            arr[:c_out] = apply_eo_unpack(arr[:c_out])
    clip_min = np.array([_m2c(v & 0xFFFF) for v in q1[:c_out]], dtype=np.int64)
    clip_max = np.array([_m2c((v >> 16) & 0xFFFF) for v in q1[:c_out]],
                        dtype=np.int64)
    return QParams(
        Bias=q0[:c_out].copy(), clip_min=clip_min, clip_max=clip_max,
        shift=sh[:c_out].copy(), scale=bi[:c_out].copy(),
        aux=au[:c_out].copy(), a2=a2[:c_out].copy(),
    )


def read_qparam_lanes(weights: bytes, rec: WeightRecord,
                      logical: bool = True):
    """Read ``(Bias, clip_min, clip_max, shift, Scale, aux, a2)`` arrays.

    With ``logical=True`` the EO layers are de-interleaved to logical channel
    order; the returned arrays have length ``C_out``.
    """
    qp = logical_qparams(weights, rec)
    lanes = (qp.Bias, qp.clip_min, qp.clip_max, qp.shift, qp.scale,
             qp.aux, qp.a2)
    if logical:
        return lanes
    raw = _read_lanes_raw(weights, rec)
    q0, q1, sh, bi, au, a2 = raw
    lo = np.array([_m2c(v & 0xFFFF) for v in q1], dtype=np.int64)
    hi = np.array([_m2c((v >> 16) & 0xFFFF) for v in q1], dtype=np.int64)
    return q0, lo, hi, sh, bi, au, a2


def logical_qparams(weights: bytes, rec: WeightRecord) -> "QParams":
    """Return the true CEVA qparam record of one layer in logical order."""
    eo = rec.name in EO_LAYERS and (rec.c_out % 2 == 0)
    return _qparams_from_lanes(_read_lanes_raw(weights, rec), rec.c_out, eo)


def _extract_s_acc_raw(c: ConvDesc) -> np.ndarray:
    """Read the stored int32-accumulator scale array of one conv."""
    meta = getattr(c, "_meta", None)
    if c.layout == "head":
        t = c.tail
        pos = t.find(b"\x08\x00\x00\x00")
        if pos < 0:
            raise QDataError(f"{c.name}: head tail has no 08 00 00 00 marker")
        n1 = struct.unpack_from("<I", t, pos + 4)[0]
        n2 = struct.unpack_from("<I", t, pos + 8)[0]
        if n2 == c.c_out:
            off = pos + 12
        elif n1 == c.c_out:
            off = pos + 8
        else:
            raise QDataError(f"{c.name}: head s_acc count {n1}/{n2} != {c.c_out}")
        if off + 4 * c.c_out > len(t):
            raise QDataError(f"{c.name}: head s_acc array overruns tail")
        return np.frombuffer(t, dtype="<f4", count=c.c_out,
                             offset=off).astype(np.float64).copy()
    if meta is None:
        raise QDataError(f"{c.name}: descriptor has no metadata reference")
    off = c.body_off + 0xA1
    if off + 4 * c.c_out > len(meta):
        raise QDataError(f"{c.name}: regular s_acc array overruns metadata")
    return np.frombuffer(meta, dtype="<f4", count=c.c_out,
                         offset=off).astype(np.float64).copy()


def extract_s_acc(conv_desc: ConvDesc) -> np.ndarray:
    """Return the stored int32-accumulator scale ``s_acc[C_out]``."""
    if conv_desc.s_acc is None:
        conv_desc.s_acc = _extract_s_acc_raw(conv_desc)
    return np.asarray(conv_desc.s_acc, dtype=np.float64)


def extract_s_out(conv_desc: ConvDesc) -> np.ndarray:
    """Return the activation/logit scale ``s_out[C_out]``.

    Inline (head-layout) descriptors store it directly at body+0x3A; regular
    descriptors derive it from ``s_acc`` and the qparam identity.
    """
    if conv_desc.s_out is not None:
        return np.asarray(conv_desc.s_out, dtype=np.float64)
    if conv_desc.layout == "head":
        meta = getattr(conv_desc, "_meta", None)
        if meta is None:
            raise QDataError(f"{conv_desc.name}: no metadata reference")
        off = conv_desc.body_off + 0x3A
        conv_desc.s_out = np.frombuffer(meta, dtype="<f4",
                                        count=conv_desc.c_out,
                                        offset=off).astype(np.float64).copy()
        return conv_desc.s_out
    qp = conv_desc.qparams
    if qp is None:
        raise QDataError(f"{conv_desc.name}: qparams not attached")
    conv_desc.s_out = (extract_s_acc(conv_desc)
                       * np.exp2(qp.shift.astype(np.float64) + 14.0
                                 + qp.a2.astype(np.float64))
                       / qp.scale.astype(np.float64))
    return np.asarray(conv_desc.s_out, dtype=np.float64)



def _solve_geometry(span: int, c_out: int, c_in: int) -> Tuple[int, int, bool, int]:
    """Return (c_out_pad, k_store, channel_padded, k_sem) from the byte span."""
    if span <= 0 or c_in <= 0 or c_out <= 0:
        return c_out, 0, False, 0
    cands = [(c_out, False)]
    for a in (4, 8):
        ce = _align(c_out, a)
        if ce != c_out and ce not in {c[0] for c in cands}:
            cands.append((ce, True))
    for ce, padded in cands:
        denom = 2 * c_in * ce
        if span % denom:
            continue
        k2 = span // denom
        k = int(round(math.isqrt(k2)))
        if k * k == k2 and k in (1, 2, 3, 4):
            k_sem = 1 if k == 1 else 3
            return ce, k, padded, k_sem
    return c_out, 0, False, 0


def _parse_weight_sections(weights: bytes, convs: List[ConvDesc],
                           sections: List[MiniSection]) -> List[WeightRecord]:
    """Parse every record in every mini-container and solve its geometry."""
    recs: List[WeightRecord] = []
    for sec in sections:
        for k in range(sec.n_records):
            off = sec.record_table_start + 0x2C * k
            vals = list(struct.unpack_from("<11I", weights, off))
            # Continuation sections store all offsets relative to the section
            # base; normalise them to weights-section-relative absolute offsets.
            if sec.base:
                for fi in (0, 1, 2, 3, 4, 5, 7, 8, 10):
                    if vals[fi]:
                        vals[fi] += sec.base
            start = vals[0]
            if not (0 < start < len(weights)) or vals[1] <= start:
                continue
            bos = vals[8]
            blayer = bcount = -1
            if 0 < bos <= len(weights) - 8:
                blayer = _u32(weights, bos)
                bcount = _u32(weights, bos + 4)
            r = WeightRecord(index=len(recs), off=off, offsets=vals,
                             block_off=bos, block_layer=blayer,
                             block_count=bcount, start=start,
                             end=len(weights), weight_start=start,
                             weight_bytes=vals[1] - start, section=sec.index,
                             qparam0_off=vals[1], qparam1_off=vals[2],
                             shift_off=vals[3], bias_off=vals[4],
                             aux_off=vals[5], aux2_off=vals[7])
            recs.append(r)
            sec.records.append(r)
    if len(recs) != len(convs):
        raise QDataError(f"record/conv count mismatch: {len(recs)} records, "
                         f"{len(convs)} conv descriptors")
    # Map, in order, to the metadata conv descriptors, and solve C_in/k.
    by_num = {_layer_number(c.name): c for c in convs}
    for i, (r, c) in enumerate(zip(recs, convs)):
        r.name = c.name
        c.weight_index = i
        num = _layer_number(c.name)
        candidates: List[int] = []
        parent = _PARENT.get(num)
        if parent is not None and by_num.get(parent) is not None:
            candidates.append(by_num[parent].c_out)
        # Fallbacks for synthesized graphs whose layer numbers do not follow
        # the stock backbone: the previous conv, the input, then any earlier
        # conv (route).  The first candidate whose span is exact wins.
        if i > 0:
            candidates.append(convs[i - 1].c_out)
        candidates.append(_INPUT_CHANNELS)
        candidates.extend(pc.c_out for pc in convs[:i])
        seen: set[int] = set()
        uniq: List[int] = []
        for v in candidates:
            if v > 0 and v not in seen:
                seen.add(v)
                uniq.append(v)
        c_in = 0
        ce = kst = ksem = 0
        padded = False
        for cand in uniq:
            ce, kst, padded, ksem = _solve_geometry(r.weight_bytes, c.c_out, cand)
            if kst:
                c_in = cand
                break
        if kst == 0:
            raise QDataError(f"{c.name}: span {r.weight_bytes} does not match "
                             f"any C_in/k_store geometry (tried {uniq})")
        r.c_out, r.c_out_pad, r.c_in, r.k, r.storage_k = c.c_out, ce, c_in, kst, kst
        r.channel_padded = padded
        r.padded = (kst != ksem)
        r.exact = (r.weight_bytes == 2 * c_in * ce * kst * kst)
        r.k_sem = ksem
        c.c_in, c.c_out_pad, c.k_store, c.k_sem = c_in, ce, kst, ksem
        # The 4x4 phase layout proves stride 2 for those layers; 1x1 heads are
        # stride 1.  Dense layers keep the descriptor stride (body+0x4B/4F).
        if kst == 4:
            c.stride = 2
        elif kst == 1:
            c.stride = 1
        c.sh = c.sw = c.stride
        c.eo = (c.name in EO_LAYERS and c.c_out % 2 == 0)
        c.qparams = logical_qparams(weights, r)
        c.s_acc = _extract_s_acc_raw(c)
        if c.layout == "head":
            off = c.body_off + 0x3A
            c.s_out = np.frombuffer(c._meta, dtype="<f4", count=c.c_out,
                                     offset=off).astype(np.float64).copy()
        else:
            c.s_out = (c.s_acc
                       * np.exp2(c.qparams.shift.astype(np.float64) + 14.0
                                 + c.qparams.a2.astype(np.float64))
                       / c.qparams.scale.astype(np.float64))
        sec = sections[r.section]
    # second pass: section-level bookkeeping (block table starts, payload)
    for sec in sections:
        valid = [r for r in sec.records if r.weight_bytes > 0]
        if valid:
            sec.payload_start = min(r.start for r in valid)
            sec.block_table_end = sec.payload_start
            sec.block_table_start = sec.record_table_end
    # end-of-record / aux2 boundaries and tile blocks
    for sec in sections:
        sec_recs = [r for r in sec.records if r.weight_bytes > 0]
        first_block = min((r.block_off for r in sec_recs if r.block_off > 0),
                          default=sec.end)
        for j, r in enumerate(sec_recs):
            nxt = sec_recs[j + 1].start if j + 1 < len(sec_recs) else first_block
            r.end = nxt
        # tile descriptor blocks: off[8] boundaries inside [first_block, sec.end]
        blocks = sorted(r.block_off for r in sec_recs if r.block_off > 0)
        for j, r in enumerate(sec_recs):
            if r.block_off <= 0:
                continue
            later = [b for b in blocks if b > r.block_off]
            r.block_end = later[0] if later else sec.end
    return recs


def _tile_weights(weights: bytes, sections: List[MiniSection]) -> List[Tensor]:
    """Tile every byte of the weights payload into named tensors.

    Order of emission (contiguous within each section):
      section_header, record_table, block_table,
      for each record: conv_weight, qparam0, qparam1, shift, bias, aux, aux2,
      for each record: block_desc.
    """
    tensors: List[Tensor] = []

    def add(kind: str, a: int, b: int, layer: Optional[str], dtype: str,
            detail: str = "") -> None:
        if b <= a:
            return
        elems = 0
        if dtype == "int16":
            elems = (b - a) // 2
        elif dtype == "float32":
            elems = (b - a) // 4
        elif dtype == "u8":
            elems = b - a
        tensors.append(Tensor(kind=kind, start=a, end=b, layer=layer,
                              dtype=dtype, elements=elems, detail=detail))

    for sec in sections:
        add("section_header", sec.base, sec.base + 0x50, None, "u8",
            f"{sec.name} header+magic")
        add("record_table", sec.record_table_start, sec.record_table_end, None,
            "u8", f"{sec.name} {sec.n_records} records")
        add("block_table", sec.block_table_start, sec.block_table_end, None,
            "u8", f"{sec.name} tile table")
        sec_recs = [r for r in sec.records if r.weight_bytes > 0]
        for r in sec_recs:
            add("conv_weight", r.weight_start, r.qparam0_off, r.name, "int16",
                f"C_out={r.c_out} C_in={r.c_in} k_store={r.k}")
            add("qparam0", r.qparam0_off, r.qparam1_off, r.name, "u8",
                f"{4 * r.c_out_pad} B / C_out_pad={r.c_out_pad}")
            add("qparam1", r.qparam1_off, r.shift_off, r.name, "u8",
                f"{4 * r.c_out_pad} B")
            add("shift", r.shift_off, r.bias_off, r.name, "u8",
                f"align8(C_out_pad)={_align(r.c_out_pad, 8)} B")
            add("bias", r.bias_off, r.aux_off, r.name, "int16",
                f"align8(C_out_pad)={_align(r.c_out_pad, 8)} int16")
            add("aux", r.aux_off, r.aux2_off, r.name, "u8",
                f"align8(C_out_pad)={_align(r.c_out_pad, 8)} B")
            add("aux2", r.aux2_off, r.end, r.name, "u8",
                f"align8(C_out_pad)={_align(r.c_out_pad, 8)} B")
        for r in sec_recs:
            if r.block_off > 0:
                add("block_desc", r.block_off, r.block_end, r.name, "u8",
                    "tile/stream descriptor block")
    # continuity is a hard invariant
    prev = 0
    for t in tensors:
        if t.start != prev:
            raise QDataError(f"weight tiling gap at 0x{t.start:X} (prev 0x{prev:X})")
        prev = t.end
    if prev != len(weights):
        raise QDataError(f"weight tiling ends at 0x{prev:X}, expected 0x{len(weights):X}")
    return tensors


# --------------------------------------------------------------------------
# graph reconstruction
# --------------------------------------------------------------------------
def _build_graph(convs: List[ConvDesc], inp: Optional[InputDesc],
                 recs: List[WeightRecord]) -> List[GraphLayer]:
    layers: List[GraphLayer] = []
    by_name = {c.name: c for c in convs}
    by_num = {_layer_number(c.name): c for c in convs}
    W = inp.width if inp else 0
    H = inp.height if inp else 0
    C = inp.channels if inp else 3
    idx = 0
    if inp:
        layers.append(GraphLayer(idx=0, name="data", kind="input",
                                 in_shape=(C, H, W), out_shape=(C, H, W),
                                 proven=("name", "W", "H"), inferred=("C",)))
        idx = 1
    cw, ch = W, H
    order = [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 17, 18, 19, 20]
    for num in order:
        if num == 9:
            # layer8-maxpool downsamples before layer9
            in_w, in_h = cw, ch
            cw, ch = (cw + 1) // 2, (ch + 1) // 2
            layers.append(GraphLayer(idx=idx, name="layer8-maxpool",
                                     kind="maxpool", in_shape=(C, in_h, in_w),
                                     out_shape=(C, ch, cw), k=2, s=2, p=0,
                                     proven=("s=2",), inferred=("kernel",)))
            idx += 1
        c = by_num.get(num)
        if c is None:
            continue
        if num == 17:
            # layer15-route + layer16-maxpool are between layer13 and layer17
            src = by_num.get(9)
            cw, ch = (cw + 1) // 2, (ch + 1) // 2
            layers.append(GraphLayer(idx=idx, name="layer15-route", kind="route",
                                     in_shape=(src.c_out if src else c.c_in, ch * 2, cw * 2),
                                     out_shape=(c.c_in, ch * 2, cw * 2),
                                     proven=("C_in=64 from layer9",),
                                     inferred=("route selection",)))
            idx += 1
            layers.append(GraphLayer(idx=idx, name="layer16-maxpool", kind="maxpool",
                                     in_shape=(c.c_in, ch * 2, cw * 2),
                                     out_shape=(c.c_in, ch, cw), k=2, s=2, p=0,
                                     proven=("s=2",), inferred=("kernel",)))
            idx += 1
        s = c.stride
        k = c.k_sem
        p = 1 if (k == 3 and s == 1) else (1 if k == 3 and s == 2 else 0)
        in_w, in_h = cw, ch
        out_w = (in_w + 2 * p - k) // s + 1 if in_w else 0
        out_h = (in_h + 2 * p - k) // s + 1 if in_h else 0
        rec = recs[c.weight_index] if c.weight_index is not None else None
        layers.append(GraphLayer(
            idx=idx, name=c.name, kind="conv",
            in_shape=(c.c_in, in_h, in_w), out_shape=(c.c_out, out_h, out_w),
            k=k, s=s, p=p,
            weight_off=rec.weight_start if rec else None,
            weight_bytes=rec.weight_bytes if rec else None,
            scale_count=c.scale_count,
            proven=("c_out", "c_in", "k_sem", "k_store", "weight_span",
                    "scale_count", "scale_offsets"),
            inferred=("stride", "H", "W", "pad"),
        ))
        c.spatial_out = (out_w, out_h)
        idx += 1
        cw, ch = out_w, out_h
        C = c.c_out
    return layers


def _infer_graph_layers_from_strings(toks: List[StrToken]) -> List[Tuple[str, str]]:
    """Return the de-duplicated (layer-name, sublayer) sequence from metadata."""
    seq: List[Tuple[str, str]] = []
    seen_last = None
    for t in toks:
        m = _LAYER_RE.match(t.text)
        if not m:
            continue
        base = m.group(1)
        sub = m.group(2)
        key = (base, sub)
        if key == seen_last:
            continue
        if seq and seq[-1] == key:
            continue
        seq.append(key)
        seen_last = key
    return seq


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def parse_qdata(raw: bytes) -> QDataModel:
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise TypeError("raw must be bytes-like")
    raw = bytes(raw)
    if len(raw) < HEADER_SIZE:
        raise QDataError("file shorter than 64-byte header")
    if raw[0:16] != MAGIC:
        raise QDataError("bad magic: expected 09 00 00 00 'XM6NeuPro\\0\\0\\0'")
    magic_version = _u32(raw, 0)
    meta_size = _u32(raw, 0x40)
    weights_size = _u32(raw, 0x44)
    revision = _u32(raw, 0x48)
    year = _u32(raw, 0x4C)
    total = HEADER_SIZE + meta_size + weights_size
    if total > len(raw):
        raise QDataError(f"truncated container: header wants {total}, have {len(raw)}")
    header = Header(raw=raw[:HEADER_SIZE], magic_version=magic_version,
                    meta_size=meta_size, weights_size=weights_size,
                    revision=revision, year=year)
    meta = raw[META_OFF:META_OFF + meta_size]
    weights = raw[META_OFF + meta_size:META_OFF + meta_size + weights_size]

    segs, toks = tokenize_metadata(meta)
    convs = _parse_conv_descriptors(meta)
    inp = _parse_input_descriptor(meta, toks, convs)
    sections = _find_sections(weights)
    recs = _parse_weight_sections(weights, convs, sections)
    tensors = _tile_weights(weights, sections)
    layers = _build_graph(convs, inp, recs)

    model = QDataModel(raw=raw, header=header, meta_raw=meta,
                       weights_raw=weights, segments=segs, strings=toks,
                       convs=convs, input_desc=inp, weight_records=recs,
                       tensor_list=tensors, layers=layers, sections=sections,
                       builder=(weights[0x38:0x3C] == b"XSK1"))
    model.notes.append(f"metadata_strings={len(toks)}")
    model.notes.append(f"conv_descriptors={len(convs)}")
    model.notes.append(f"weight_sections={len(sections)}")
    model.notes.append(f"weight_records={len(recs)}")
    model.notes.append(f"weight_tensors={len(tensors)}")
    seq = _infer_graph_layers_from_strings(toks)
    model.sublayer_sequence = seq
    model.graph_sequence = seq
    return model


def serialize_qdata(model: QDataModel) -> bytes:
    """Reassemble a blob from its parsed/built components.

    The metadata is rebuilt from the field segments (not from a cached copy),
    which proves the tokeniser is exactly invertible.
    """
    meta = bytearray(segments_to_bytes(model.segments))
    if bytes(meta) != model.meta_raw:
        raise QDataError("metadata segment round-trip mismatch")
    # meta_size / weights_size live at the *start of the metadata*, i.e. at
    # file offsets 0x40 / 0x44 (the 64-byte header ends at 0x3F).
    struct.pack_into("<I", meta, 0x00, len(meta))
    struct.pack_into("<I", meta, 0x04, len(model.weights_raw))
    out = bytes(model.header.raw) + bytes(meta) + model.weights_raw
    return out


# --------------------------------------------------------------------------
# weight (un)packing -- silicon-verified hardware layouts
# --------------------------------------------------------------------------
def _tiled_index(o: int, i: int, ky: int, kx: int, c_in: int, k_store: int,
                 tile_o: int = TILE_O) -> int:
    """Legacy C-tiled fallback used only by non-aligned synthetic graphs."""
    return (((o // tile_o) * c_in + i) * k_store + ky) * (tile_o * k_store) \
        + (o % tile_o) * k_store + kx


def _tile_for(k_store: int) -> int:
    """Channel tile: 8 for k_store 3/4, 4 for the 1x1 heads (align4)."""
    return 4 if k_store == 1 else TILE_O


def _kernel_cells(k_store: int) -> List[Tuple[int, int]]:
    """Semantic (ky,kx) cells in row-major 3x3 order.

    For ``k_store == 4`` the 9 real cells are the silicon-proven 2x2-quadrant
    stencil ``STENCIL_4x4``; for ``k_store == 3`` the ordinary 0..2 x 0..2
    grid; for ``k_store == 1`` the single cell.
    """
    if k_store == 4:
        return [(f // 4, f % 4) for f in STENCIL_4x4]
    if k_store == 3:
        return [(e // 3, e % 3) for e in range(9)]
    if k_store == 1:
        return [(0, 0)]
    raise QDataError(f"unsupported k_store={k_store}")


def _eo_active(name: Optional[str], c_out: int) -> bool:
    return bool(name in EO_LAYERS and c_out % 2 == 0)


# -- exact hardware index maps ---------------------------------------------
def _phase4_index(o: int, i: int, ky: int, kx: int, c_in: int,
                  c_out_pad: int) -> int:
    if c_out_pad % 8 == 0:
        return ((((o // 8) * c_in + i) * 4 + ky) * 8 + (o % 8)) * 4 + kx
    return _tiled_index(o, i, ky, kx, c_in, 4, _tile_for(4))


def _dense_index(o: int, i: int, ky: int, kx: int, c_in: int,
                 c_out_pad: int, name: Optional[str]) -> int:
    if c_in % 4 == 0 and c_out_pad % 4 == 0:
        kk = ky * 3 + kx
        if name == "layer6-conv" and c_out_pad % 8 == 0:
            return ((((o // 8) * (c_in // 4) + (i // 4)) * 9 + kk) * 8
                    + (o % 8)) * 4 + (i % 4)
        return ((((o // 4) * (c_in // 4) + (i // 4)) * 9 + kk) * 4
                + (o % 4)) * 4 + (i % 4)
    return _tiled_index(o, i, ky, kx, c_in, 3, _tile_for(3))


def _1x1_index(o: int, i: int, c_in: int,
               c_out_pad: Optional[int] = None) -> int:
    """Exact 4x4-tiled 1x1 head index (or legacy fallback for synthetic)."""
    if c_in % 4 == 0 and (c_out_pad is None or c_out_pad % 4 == 0):
        return (((o // 4) * (c_in // 4) + (i // 4)) * 4
                + (o % 4)) * 4 + (i % 4)
    return _tiled_index(o, i, 0, 0, c_in, 1, _tile_for(1))


def unpack_conv_weights(record: WeightRecord, weights: bytes) -> np.ndarray:
    """Return a logical ``(C_out_pad, C_in, k_sem, k_sem)`` int16 array.

    Dispatches on the silicon-verified storage layout:

    * ``k_store == 4``  -> ``(O//8, I, 4, 8, 4)`` 2x2-quadrant phase slot
    * ``k_store == 3``  -> ``(O//4, I//4, 3, 3, 4, 4)`` or layer6 ``8x4``
    * ``k_store == 1``  -> 4x4-tiled ``(O//4, I//4, 4, 4)``

    EO layers are de-interleaved to logical channel order.
    """
    k = record.k
    if k <= 0:
        raise QDataError(f"{record.name}: unresolved storage kernel")
    raw = np.frombuffer(weights, dtype="<i2", count=record.weight_bytes // 2,
                        offset=record.weight_start)
    O, I = int(record.c_out_pad), int(record.c_in)
    ks = 3 if k == 4 else k
    cells = _kernel_cells(k)
    if len(cells) != ks * ks:
        raise QDataError(f"{record.name}: cell count {len(cells)} != {ks*ks}")
    if k == 4 and O % 8 == 0:
        arr = np.asarray(raw).reshape(O // 8, I, 4, 8, 4) \
            .transpose(0, 3, 1, 2, 4).reshape(O, I, 4, 4)
        out = np.empty((O, I, 3, 3), dtype=np.int16)
        for e, (ky, kx) in enumerate(cells):
            out[:, :, e // 3, e % 3] = arr[:, :, ky, kx]
    elif k == 3 and I % 4 == 0 and O % 4 == 0:
        if record.name == "layer6-conv" and O % 8 == 0:
            arr = np.asarray(raw).reshape(O // 8, I // 4, 3, 3, 8, 4) \
                .transpose(0, 4, 1, 5, 2, 3).reshape(O, I, 3, 3)
        else:
            arr = np.asarray(raw).reshape(O // 4, I // 4, 3, 3, 4, 4) \
                .transpose(0, 4, 1, 5, 2, 3).reshape(O, I, 3, 3)
        out = arr
    elif k == 1:
        out = np.empty((O, I), dtype=np.int16)
        if I % 4 == 0 and O % 4 == 0:
            out = (np.asarray(raw).reshape(O // 4, I // 4, 4, 4)
                   .transpose(0, 2, 1, 3).reshape(O, I))
        else:
            for o in range(O):
                for i in range(I):
                    out[o, i] = raw[_1x1_index(o, i, I, O)]
    else:
        out = np.zeros((O, I, ks, ks), dtype=np.int16)
        for o in range(O):
            for i in range(I):
                for e, (ky, kx) in enumerate(cells):
                    if k == 4:
                        idx = _phase4_index(o, i, ky, kx, I, O)
                    elif k == 3:
                        idx = _dense_index(o, i, ky, kx, I, O, record.name)
                    else:
                        idx = _1x1_index(o, i, I, O)
                    out[o, i, e // ks, e % ks] = raw[idx]
    if _eo_active(record.name, record.c_out):
        out = apply_eo_unpack(out, record.c_out)
    return np.ascontiguousarray(out)


def pack_conv_weights(arr: np.ndarray, c_out: int, c_in: int, k_store: int,
                      zero_pad: bool = True,
                      name: Optional[str] = None) -> bytes:
    """Serialize a logical 3x3 kernel with the exact silicon tiling.

    ``arr`` is ``(C_out, C_in, 3, 3)`` for ``k_store in (3, 4)``.  Padding
    output rows (``o >= C_out``) and the 7 structural 4x4 cells are strictly
    zero.  EO layers are interleaved to hardware even/odd order.
    """
    arr = np.asarray(arr, dtype=np.int16)
    ks = 3 if k_store == 4 else k_store
    if arr.shape != (c_out, c_in, ks, ks):
        raise ValueError(f"expected {(c_out, c_in, ks, ks)}, got {arr.shape}")
    tile_o = _tile_for(k_store)
    o_pad = _align(c_out, tile_o)
    full = np.zeros((o_pad, c_in, ks, ks), dtype=np.int16)
    full[:c_out] = arr
    if _eo_active(name, c_out):
        full = apply_eo_pack(full, c_out)
    if k_store == 4:
        slot = np.zeros((o_pad, c_in, 4, 4), dtype=np.int16)
        for e, (ky, kx) in enumerate(_kernel_cells(4)):
            slot[:, :, ky, kx] = full[:, :, e // 3, e % 3]
        if o_pad % 8 == 0:
            return slot.reshape(o_pad // 8, 8, c_in, 4, 4) \
                .transpose(0, 2, 3, 1, 4).reshape(-1).tobytes()
        out = np.zeros(o_pad * c_in * 16, dtype=np.int16)
        for o in range(c_out):
            for i in range(c_in):
                for e, (ky, kx) in enumerate(_kernel_cells(4)):
                    out[_phase4_index(o, i, ky, kx, c_in, o_pad)] = \
                        full[o, i, e // 3, e % 3]
        return out.tobytes()
    if k_store == 3:
        if c_in % 4 == 0 and o_pad % 4 == 0:
            if name == "layer6-conv" and o_pad % 8 == 0:
                return full.reshape(o_pad // 8, 8, c_in // 4, 4, 3, 3) \
                    .transpose(0, 2, 4, 5, 1, 3).reshape(-1).tobytes()
            return full.reshape(o_pad // 4, 4, c_in // 4, 4, 3, 3) \
                .transpose(0, 2, 4, 5, 1, 3).reshape(-1).tobytes()
        out = np.zeros(o_pad * c_in * 9, dtype=np.int16)
        for o in range(c_out):
            for i in range(c_in):
                for e, (ky, kx) in enumerate(_kernel_cells(3)):
                    out[_dense_index(o, i, ky, kx, c_in, o_pad, name)] = \
                        full[o, i, e // 3, e % 3]
        return out.tobytes()
    raise QDataError(f"pack_conv_weights: unsupported k_store={k_store}")


# --------------------------------------------------------------------------
# 1x1 detection heads -- exact 4x4 tiled (O//4, I//4, 4, 4) layout
# --------------------------------------------------------------------------
def unpack_1x1(record_or_raw, c_out_pad: Optional[int] = None,
               c_in: Optional[int] = None,
               weights: Optional[bytes] = None,
               c_out: Optional[int] = None) -> np.ndarray:
    """Decode a 1x1 head to ``(C_out_pad, C_in)`` int16.

    Accepts either a :class:`WeightRecord` (+ the weights bytes) or the raw
    weight span.  Padding output channels (``o >= C_out``) are *not* dropped;
    callers slice ``[:C_out]`` when they want the semantic tensor.
    """
    name = None
    if isinstance(record_or_raw, WeightRecord):
        rec = record_or_raw
        if weights is None:
            raise ValueError("weights bytes required with a WeightRecord")
        c_out_pad = rec.c_out_pad if c_out_pad is None else c_out_pad
        c_in = rec.c_in if c_in is None else c_in
        c_out = rec.c_out if c_out is None else c_out
        name = rec.name
        raw = np.frombuffer(weights, dtype="<i2", count=rec.weight_bytes // 2,
                            offset=rec.weight_start)
    else:
        raw = np.frombuffer(record_or_raw, dtype="<i2")
    if c_out_pad is None or c_in is None:
        raise ValueError("c_out_pad and c_in are required")
    raw = np.asarray(raw, dtype=np.int16)
    if raw.size != c_out_pad * c_in:
        raise QDataError(f"1x1 span {raw.size} != {c_out_pad}*{c_in}")
    if c_in % 4 == 0 and c_out_pad % 4 == 0:
        out = (raw.reshape(c_out_pad // 4, c_in // 4, 4, 4)
               .transpose(0, 2, 1, 3).reshape(c_out_pad, c_in))
    else:
        out = np.zeros((c_out_pad, c_in), dtype=np.int16)
        for o in range(c_out_pad):
            for i in range(c_in):
                out[o, i] = raw[_1x1_index(o, i, c_in, c_out_pad)]
    if _eo_active(name, c_out if c_out is not None else c_out_pad):
        out = apply_eo_unpack(out, c_out)
    return out


def pack_1x1(arr: np.ndarray, c_out_pad: Optional[int] = None,
             zero_pad: bool = True, c_out: Optional[int] = None,
             name: Optional[str] = None) -> bytes:
    """Serialize a ``(C_out, C_in)`` 1x1 head to the 4x4 tiled layout.

    ``c_out_pad`` defaults to ``align4(C_out)``.  Padding rows are strictly
    zero when ``zero_pad`` is true.
    """
    arr = np.asarray(arr, dtype=np.int16)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D (C_out, C_in) array, got {arr.shape}")
    c_out = arr.shape[0] if c_out is None else int(c_out)
    c_in = arr.shape[1]
    c_out_pad = _align(c_out, 4) if c_out_pad is None else int(c_out_pad)
    if c_out_pad < c_out:
        raise ValueError(f"c_out_pad {c_out_pad} < C_out {c_out}")
    full = np.zeros((c_out_pad, c_in), dtype=np.int16)
    full[:min(c_out, c_out_pad)] = arr[:min(c_out, c_out_pad)]
    if not zero_pad and arr.shape[0] >= c_out_pad:
        full = arr[:c_out_pad].copy()
    if _eo_active(name, c_out):
        full = apply_eo_pack(full, c_out)
    if c_in % 4 == 0 and c_out_pad % 4 == 0:
        return full.reshape(c_out_pad // 4, 4, c_in // 4, 4) \
            .transpose(0, 2, 1, 3).reshape(-1).tobytes()
    out = np.zeros(c_out_pad * c_in, dtype=np.int16)
    for o in range(c_out_pad):
        for i in range(c_in):
            out[_1x1_index(o, i, c_in, c_out_pad)] = full[o, i]
    return out.tobytes()



# --------------------------------------------------------------------------
# true CEVA NeuPro-S qparam record
# --------------------------------------------------------------------------
def _np_scalar(x):
    a = np.asarray(x)
    return a.item() if a.ndim == 0 else a


def pack_clip_pair(clip_min, clip_max):
    """Pack ``(clip_min, clip_max)`` as ``lo16=clip_min, hi16=clip_max``."""
    lo = np.asarray(clip_min, dtype=np.int64).astype(np.uint32) & 0xFFFF
    hi = np.asarray(clip_max, dtype=np.int64).astype(np.uint32) & 0xFFFF
    out = (hi << 16) | lo
    return int(out) if np.ndim(out) == 0 else out


def unpack_clip_pair(q1):
    """Inverse of :func:`pack_clip_pair` -> ``(clip_min, clip_max)`` int16s."""
    q = np.asarray(q1, dtype=np.uint32)
    lo = q & 0xFFFF
    hi = (q >> 16) & 0xFFFF
    lo = np.where(lo >= 0x8000, lo.astype(np.int64) - 0x10000, lo)
    hi = np.where(hi >= 0x8000, hi.astype(np.int64) - 0x10000, hi)
    return _np_scalar(lo), _np_scalar(hi)


def compute_safe_clips(scale, a2):
    """Return wrap-free ``(clip_min, clip_max)`` for a layer's scale/a2.

    ``clip_max`` is the largest integer with
    ``round(clip_max * Scale / 2^(14+a2)) <= 32767``; ``clip_min`` is the
    smallest integer ``>= -32768`` with
    ``round(clip_min * Scale / 2^14) >= -32767``.  These bounds guarantee
    **zero signed int16 wraps** for the exact silicon forward op.
    """
    s_arr = np.atleast_1d(np.asarray(scale, dtype=np.float64)).ravel()
    e_arr = np.atleast_1d(np.asarray(a2, dtype=np.int64)).ravel()
    if s_arr.size == 1 and e_arr.size > 1:
        s_arr = np.repeat(s_arr, e_arr.size)
    if e_arr.size == 1 and s_arr.size > 1:
        e_arr = np.repeat(e_arr, s_arr.size)
    if s_arr.size != e_arr.size:
        raise ValueError("scale and a2 must be broadcast-compatible")
    cmax = np.empty(s_arr.size, dtype=np.int64)
    cmin = np.empty(s_arr.size, dtype=np.int64)
    for j, (s, e) in enumerate(zip(s_arr, e_arr)):
        if not np.isfinite(s) or s <= 0:
            raise ValueError(f"invalid Scale {s}")
        pos_den = 2.0 ** (14 + int(e))
        neg_den = 2.0 ** 14
        c = min(32767, int(math.floor(32767.0 * pos_den / s)))
        while c > 0 and float(np.rint(c * s / pos_den)) > 32767.0:
            c -= 1
        while c + 1 <= 32767 and float(np.rint((c + 1) * s / pos_den)) <= 32767.0:
            c += 1
        cmax[j] = c
        c = int(math.ceil(-32767.0 * neg_den / s))
        c = max(c, -32768)
        while c < 0 and float(np.rint(c * s / neg_den)) < -32767.0:
            c += 1
        while c - 1 >= -32768 and \
                float(np.rint((c - 1) * s / neg_den)) >= -32767.0:
            c -= 1
        cmin[j] = c
    if np.ndim(scale) == 0 and np.ndim(a2) == 0:
        return int(cmin[0]), int(cmax[0])
    return cmin, cmax


@dataclass(frozen=True)
class QParams:
    """The true CEVA NeuPro-S 6-lane quantization record.

    ============  ======  =================================================
    lane          type    silicon meaning
    ============  ======  =================================================
    ``Bias``      int32   added to the 32-bit MAC accumulator (off1)
    ``clip_min``  int16   clamp low bound, lo16 of off2
    ``clip_max``  int16   clamp high bound, hi16 of off2
    ``shift``     uint8   post-bias shift (13..17), off3
    ``scale``     uint16  ``Scale`` in [16384, 32767], off4
    ``aux``       uint8   ``post_scale_shift_base == 14``, off5
    ``a2``        int8    ``a2 in {-3,-2,-1,0}``, off7
    ============  ======  =================================================

    The exact scale identity is::

        s_out[o] = s_acc[o] * 2^(shift[o] + 14 + a2[o]) / Scale[o]

    ``q0``/``q1``/``bias``/``aux2`` are compatibility aliases for the physical
    lanes ``(Bias, packed_clips, Scale, a2)``.
    """

    Bias: Any
    clip_min: Any
    clip_max: Any
    shift: Any
    scale: Any
    aux: Any
    a2: Any

    # -- physical-lane aliases -------------------------------------------
    @property
    def q0(self):
        return self.Bias

    @property
    def q1(self):
        return pack_clip_pair(self.clip_min, self.clip_max)

    @property
    def bias(self):
        return self.scale

    @property
    def aux2(self):
        return self.a2

    @property
    def m(self):
        """Natural requant gain ``2^(shift+14+a2)/Scale``."""
        sh = np.asarray(self.shift, dtype=np.float64)
        a2 = np.asarray(self.a2, dtype=np.float64)
        sc = np.asarray(self.scale, dtype=np.float64)
        m = np.exp2(sh + 14.0 + a2) / sc
        return _np_scalar(m)

    @property
    def V(self):
        """Output gain ``Scale / 2^(14+a2)`` (the ``m*V == 2^shift`` form)."""
        a2 = np.asarray(self.a2, dtype=np.float64)
        sc = np.asarray(self.scale, dtype=np.float64)
        v = sc / np.exp2(14.0 + a2)
        return _np_scalar(v)

    @property
    def e(self):
        return self.a2

    @property
    def b_out(self):
        return _np_scalar(np.asarray(self.Bias, dtype=np.float64)
                          / float(1 << 31))

    def __iter__(self):
        return iter((self.q0, self.q1, self.shift, self.bias, self.aux,
                     self.aux2))


def encode_qparams(Bias, clip_min, clip_max, shift=QP_SHIFT, scale=None,
                   aux=QP_AUX, a2=0):
    """Build a :class:`QParams` from the true physical lanes.

    ``scale`` may be omitted only when ``clip_min``/``clip_max`` are already
    known and ``scale`` is supplied as keyword; this mirrors the layout of the
    six stored lanes exactly.
    """
    if scale is None:
        raise ValueError("scale (the u16 Scale lane) is required")
    return QParams(Bias=np.asarray(Bias),
                   clip_min=np.asarray(clip_min),
                   clip_max=np.asarray(clip_max),
                   shift=np.asarray(shift),
                   scale=np.asarray(scale),
                   aux=np.asarray(aux),
                   a2=np.asarray(a2))


def decode_qparams(Bias, clip_min, clip_max, shift, scale, aux=QP_AUX, a2=0):
    """Decode the true CEVA lanes into a :class:`QParams` (scalar or array)."""
    return encode_qparams(Bias, clip_min, clip_max, shift=shift, scale=scale,
                          aux=aux, a2=a2)


def decode_qparam_lanes(q0, q1, shift, scale, aux, a2):
    """Decode raw on-disk lanes (``q1`` packed) into :class:`QParams`."""
    lo, hi = unpack_clip_pair(q1)
    return QParams(Bias=np.asarray(q0), clip_min=np.asarray(lo),
                   clip_max=np.asarray(hi), shift=np.asarray(shift),
                   scale=np.asarray(scale), aux=np.asarray(aux),
                   a2=np.asarray(a2))


def qparam_lane_sizes(c_out: int) -> Tuple[int, int, int, int, int, int]:
    """Byte sizes of ``(qparam0, qparam1, shift, bias, aux, aux2)``."""
    return _buf_sizes(_align(c_out, 4))



# --------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------
def summarize_qdata(model: QDataModel) -> str:
    L: List[str] = []
    h = model.header
    L.append("XM6NeuPro (qdata) container")
    L.append(f"  size            : {len(model.raw):,} B")
    L.append(f"  sha256          : {model.sha256}")
    L.append(f"  magic_version   : {h.magic_version}")
    L.append(f"  meta_size       : {h.meta_size:,} B")
    L.append(f"  weights_size    : {h.weights_size:,} B")
    L.append(f"  revision / year : {h.revision} / {h.year}")
    L.append(f"  builder         : {model.builder}")
    if model.input_desc:
        i = model.input_desc
        L.append(f"  input           : {i.width}x{i.height}x{i.channels} "
                 f"(mirror_w={i.mirror_w})")
    L.append(f"  weight sections : {len(model.sections)} "
             f"({', '.join(s.name + ':' + str(len([r for r in s.records if r.weight_bytes>0])) for s in model.sections)})")
    L.append("")
    L.append("  idx  name              type     in(C,H,W)        out(C,H,W)       "
             "k/s/p   weight_off  bytes   scales")
    L.append("  ---  ----------------  -------  ---------------  ---------------  "
             "------  ----------  ------  ------")
    for g in model.layers:
        ish = "x".join(str(v) for v in g.in_shape) if g.in_shape else "-"
        osh = "x".join(str(v) for v in g.out_shape) if g.out_shape else "-"
        ksp = f"{g.k}/{g.s}/{g.p}" if g.k is not None else "-"
        woff = f"{g.weight_off:#010x}" if g.weight_off is not None else "-"
        wb = str(g.weight_bytes) if g.weight_bytes is not None else "-"
        sc = str(g.scale_count) if g.scale_count is not None else "-"
        L.append(f"  {g.idx:3d}  {g.name:<16s}  {g.kind:<7s}  {ish:<15s}  "
                 f"{osh:<15s}  {ksp:<6s}  {woff:<10s}  {wb:<6s}  {sc}")
    if model.convs:
        L.append("")
        L.append("  conv weight verification (byte span vs C_out*C_in*k_store^2*2):")
        L.append("    name             C_out  Cpad  C_in  k_sem k_store  bytes    "
                 "weight_off  qparam0/1  shift/bias  aux/aux2  block")
        for c in model.convs:
            r = model.weight_records[c.weight_index] if c.weight_index is not None else None
            if r is None:
                L.append(f"    {c.name:<16s} {c.c_out:5d} {c.c_out_pad:5d} "
                         f"{c.c_in:5d} {c.k_sem:5d} {c.k_store:7d}  ?")
                continue
            tag = "PAD4" if r.k == 4 else ("DENSE" if r.k == 3 else "HEAD1")
            L.append(f"    {c.name:<16s} {r.c_out:5d} {r.c_out_pad:5d} {r.c_in:5d} "
                     f"{r.k_sem:5d} {r.k:7d}  {r.weight_bytes:7d}  0x{r.weight_start:08x}  "
                     f"0x{r.qparam0_off:06x}/0x{r.qparam1_off:06x}  "
                     f"0x{r.shift_off:06x}/0x{r.bias_off:06x}  "
                     f"0x{r.aux_off:06x}/0x{r.aux2_off:06x}  0x{r.block_off:06x} {tag}")
    L.append("")
    L.append("  weights tensors (offset is relative to start of weights section):")
    L.append("    kind          layer          start       end         bytes    dtype    elems")
    for t in model.tensors:
        L.append(f"    {t.kind:<12s}  {str(t.layer or '-'):<13s}  "
                 f"{t.start:#010x}  {t.end:#010x}  {t.size:8d}  {t.dtype:<7s}  {t.elements}")
    seq = getattr(model, "graph_sequence", None) or []
    if seq:
        L.append("")
        L.append(f"  declared sub-layer name records: {len(seq)}")
    return "\n".join(L)


# --------------------------------------------------------------------------
# builder
# --------------------------------------------------------------------------
# A clean 0x9D-byte regular conv-descriptor body used by the builder.  Stock
# blobs carry stale name fragments in several of these bytes; the reader only
# relies on +0x1E/+0x1F (layout), +0x22 (C_out), +0x41/+0x42 (kH/kW) and
# +0x9D/+0xA1 (scale count/array), all of which are proven.
_CONV_BODY_TEMPLATE = bytearray(0x9D)
_CONV_BODY_TEMPLATE[0x1E] = 0x01          # regular layout marker
_CONV_BODY_TEMPLATE[0x22:0x26] = struct.pack("<I", 16)
_CONV_BODY_TEMPLATE[0x41] = 3
_CONV_BODY_TEMPLATE[0x42] = 3
_CONV_BODY_TEMPLATE = bytes(_CONV_BODY_TEMPLATE)
_CONV_TAIL_TEMPLATE = bytes(27)

# 0x6F-byte 'data' tensor descriptor template (from stock vehicle), patched
# at +0x4A (W), +0x4E (H), +0x60 (u16 mirror of W).
_DATA_TEMPLATE = bytes.fromhex(
    "05000000646174610001010000000001ffffffffffffffff0101000000"
    "2000000010000000010100000100000003000000000000000000000000"
    "00000000000000ae470138000000000080010000000100000100000008"
    "000000010003000001800108000000010000000005000000"
)
assert len(_DATA_TEMPLATE) == 0x6F, len(_DATA_TEMPLATE)

_PROLOGUE_PREFIX = bytes.fromhex(
    "00000101010000000400000000000800"
    "00200000000002000008000000200000"
    "00200000002000000040000001300000"
    "8000000000000000000000005aa5a55a"
)


@dataclass
class _BLayer:
    name: str
    kind: str                 # conv | bn | scale | act | maxpool | route
    c_in: int = 0
    c_out: int = 0
    k: int = 3
    s: int = 1
    p: int = 1
    k_store: int = 3
    route: Tuple[str, ...] = ()


def _default_skeleton_stack(c_in: int, c_out: int) -> List[_BLayer]:
    """A small Conv/BN/Scale/Act stack ending in a c_out-channel head."""
    chans = [c_in, 16, 32, 64]
    stack: List[_BLayer] = []
    idx = 1
    prev = c_in
    for c in chans[1:]:
        stack.append(_BLayer(f"layer{idx}-bn", "bn", prev, c))
        stack.append(_BLayer(f"layer{idx}-scale", "scale", c, c))
        stack.append(_BLayer(f"layer{idx}-act", "act", c, c))
        stack.append(_BLayer(f"layer{idx}-conv", "conv", prev, c, 3, 1, 1, 3))
        prev = c
        idx += 1
    stack.append(_BLayer(f"layer{idx}-bn", "bn", prev, c_out))
    stack.append(_BLayer(f"layer{idx}-scale", "scale", c_out, c_out))
    stack.append(_BLayer(f"layer{idx}-act", "act", c_out, c_out))
    # keypoint head is a 1x1 conv (align4 channel tile), like layer13/19
    stack.append(_BLayer(f"layer{idx}-conv", "conv", prev, c_out, 1, 1, 0, 1))
    return stack


def _buf_sizes(c_out_pad: int) -> Tuple[int, int, int, int, int, int]:
    """(qparam0, qparam1, shift, bias, aux, aux2) byte sizes.

    qparams are 4 bytes per *stored* channel (align4/align8 tile); the u8 /
    int16 buffers round the stored channel count up to a multiple of 8.
    """
    a8 = _align(c_out_pad, 8)
    return 4 * c_out_pad, 4 * c_out_pad, a8, 2 * a8, a8, a8


def build_custom_qdata(width: int, height: int, out_channels: int,
                       c_in: int = 3,
                       stack: Optional[Sequence[_BLayer]] = None,
                       name: str = "XSkeleton",
                       seed: int = 0) -> bytes:
    """Build a self-consistent XM6NeuPro graph with full multi-section weights.

    The emitted blob reuses the observed container, conv-descriptor and
    mini-container grammars, so ``parse_qdata`` decodes it with the same code
    path as a stock blob.  Weight tensors are emitted in the proven C-tiled
    layout; 4x4-stored layers use the exact 9-of-16 stencil.  The blob is
    structurally faithful; ELF3 acceptance on hardware is still [B].
    """
    rng = np.random.default_rng(seed)
    if stack is None:
        stack = _default_skeleton_stack(c_in, out_channels)
    convs = [l for l in stack if l.kind == "conv"]
    if not convs:
        raise ValueError("stack must contain at least one conv layer")
    if len(convs) > 20:
        raise ValueError("builder supports at most 20 conv layers")

    # ---------------- metadata: graph name records ----------------------
    meta = bytearray()

    def put_u32(v: int) -> None:
        nonlocal meta
        meta += struct.pack("<I", v)

    def put_str(s: str) -> None:
        nonlocal meta
        enc = s.encode("ascii")
        put_u32(len(enc) + 1)
        meta += enc + b"\x00"

    put_u32(0)                       # meta_size (patched later)
    put_u32(0)                       # weights_size (patched later)
    put_u32(2)
    put_u32(2022)
    put_str("Darkent2Caffe")
    put_str("UserInputBuffer")
    put_str("data")
    put_str("data")

    rid = 1
    for l in stack:
        put_u32(0)
        put_u32(rid)
        put_u32(1)
        put_str(l.name)
        put_u32(1)
        put_str(l.name)
        rid += 1

    put_u32(0)
    put_u32(0x39)
    put_u32(1)
    put_u32(0x0D)
    put_str(name)

    # ---------------- metadata: input blob descriptor -------------------
    d = bytearray(_DATA_TEMPLATE)
    struct.pack_into("<I", d, 0x4A, width)
    struct.pack_into("<I", d, 0x4E, height)
    struct.pack_into("<H", d, 0x60, width & 0xFFFF)
    struct.pack_into("<H", d, 0x66, c_in & 0xFFFF)
    meta += d

    # ---------------- metadata: one conv descriptor per conv -----------
    for l in convs:
        meta += _CONV_PRELUDE
        put_u32(len(l.name) + 1)
        meta += l.name.encode("ascii") + b"\x00"
        body = bytearray(_CONV_BODY_TEMPLATE)
        struct.pack_into("<I", body, 0x22, l.c_out)
        body[0x41] = l.k
        body[0x42] = l.k
        # body+0x43/+0x47 = 1, body+0x4B/+0x4F = (stride_h, stride_w)
        struct.pack_into("<I", body, 0x43, 1)
        struct.pack_into("<I", body, 0x47, 1)
        struct.pack_into("<I", body, 0x4B, l.s)
        struct.pack_into("<I", body, 0x4F, l.s)
        meta += body
        put_u32(l.c_out)
        scale_vals = (rng.random(l.c_out) * 5e-3 + 1e-6).astype("<f4")
        meta += scale_vals.tobytes()
        meta += _CONV_TAIL_TEMPLATE

    meta_size = len(meta)
    struct.pack_into("<I", meta, 0x00, meta_size)

    # ---------------- weights: mini-containers --------------------------
    # Partition the convs across sections: main holds up to 8, cont1 up to 4,
    # cont2 the rest.  Records beyond the conv count are zero-filled.
    groups: List[List[_BLayer]] = []
    rest = list(convs)
    groups.append(rest[:8]); rest = rest[8:]
    if rest:
        groups.append(rest[:4]); rest = rest[4:]
    if rest:
        groups.append(rest)
    while len(groups) < 3:
        groups.append([])
    section_conv_starts = []
    acc = 0
    for g in groups:
        section_conv_starts.append(acc)
        acc += len(g)

    weights = bytearray()
    section_meta = []   # (base, nrecords, group, record_entry_dicts)
    for si, group in enumerate(groups):
        if si > 0 and not group:
            continue
        base = len(weights)
        nrec = 8 if si == 0 else len(group)
        if si == 0 and not group:
            nrec = 8
        # header
        hdr = bytearray(0x50)
        hdr[0x00:0x0C] = bytes.fromhex("010100000000000104000000")
        struct.pack_into("<I", hdr, 0x08, nrec)
        hdr[0x30] = 0x80
        struct.pack_into("<I", hdr, 0x3C, SECTION_MAGIC)
        struct.pack_into("<I", hdr, 0x44, 0x10)
        weights += hdr
        rec_off = len(weights)
        # reserve record table
        weights += bytes(0x2C * nrec)
        # tile table: one pair per record (plus a zero terminator)
        tbl_off = len(weights)
        weights += bytes(8 * (nrec + 1))
        payload_start = len(weights)
        entries = []
        for li, l in enumerate(group):
            tile_o = _tile_for(l.k_store)
            c_out_pad = _align(l.c_out, tile_o)
            if l.k_store == 1:
                arr = rng.integers(-30000, 30000,
                                   size=(l.c_out, l.c_in), dtype=np.int16)
                wbytes = pack_1x1(arr, c_out_pad=c_out_pad, name=l.name)
            else:
                arr = rng.integers(-30000, 30000,
                                   size=(l.c_out, l.c_in, 3, 3),
                                   dtype=np.int16)
                wbytes = pack_conv_weights(arr, l.c_out, l.c_in, l.k_store,
                                           name=l.name)
            w_off = len(weights)
            weights += wbytes
            q0, q1, sh, bi, au, a2 = _buf_sizes(c_out_pad)
            # Synthesize a coherent true CEVA qparam record.  Padding lanes
            # (o >= C_out) are strictly zero.
            a8 = _align(c_out_pad, 8)
            sc = np.full(a8, 0, dtype=np.int64)
            sc[:l.c_out] = rng.integers(16384, 32768, l.c_out)
            e2 = np.zeros(a8, dtype=np.int64)
            e2[:l.c_out] = rng.integers(-3, 1, l.c_out)
            cm, cx = compute_safe_clips(sc[:l.c_out].astype(np.float64),
                                        e2[:l.c_out])
            q1v = np.zeros(c_out_pad, dtype=np.uint32)
            q1v[:l.c_out] = pack_clip_pair(np.asarray(cm).ravel(),
                                           np.asarray(cx).ravel())
            bias = np.zeros(c_out_pad, dtype=np.int32)
            bias[:l.c_out] = rng.integers(-2000, 2001, l.c_out)
            shift = np.zeros(a8, dtype=np.uint8)
            shift[:l.c_out] = rng.integers(13, 18, l.c_out)
            auxv = np.zeros(a8, dtype=np.uint8)
            auxv[:l.c_out] = QP_AUX
            qs0 = len(weights); weights += bias.astype("<i4").tobytes()
            qs1 = len(weights); weights += q1v.astype("<u4").tobytes()
            shf = len(weights); weights += shift.tobytes()
            bia = len(weights); weights += sc.astype("<u2").tobytes()
            aux = len(weights); weights += auxv.tobytes()
            aux2 = len(weights); weights += e2.astype("i1").tobytes()
            while len(weights) % 64:
                weights += b"\x00"
            entries.append(dict(name=l.name, w=w_off, wend=w_off + len(wbytes),
                                q0=qs0, q1=qs1, sh=shf, bi=bia, au=aux, a2=aux2,
                                c_out=l.c_out, c_in=l.c_in, k=l.k,
                                k_store=l.k_store))
        # tile descriptor blocks
        block_off = len(weights)
        for e in entries:
            e["block"] = len(weights)
            weights += bytes(0x100)
        # pad to 64
        while len(weights) % 64:
            weights += b"\x00"
        section_end = len(weights)

        def rel(x: int) -> int:
            """Continuation-section records/tables store section-relative offsets."""
            return x - base if base else x

        # write tile table
        for j, e in enumerate(entries):
            struct.pack_into("<II", weights, tbl_off + 8 * j,
                             rel(e["block"]), rel(e["block"] + 0x50))
        # write records
        for j, e in enumerate(entries):
            # off1 is simultaneously the weight end and qparam0 start.
            vals = [rel(e["w"]), rel(e["q0"]), rel(e["q1"]), rel(e["sh"]),
                    rel(e["bi"]), rel(e["au"]), 0, rel(e["a2"]),
                    rel(e["block"]), 1, rel(tbl_off + 8 * j)]
            struct.pack_into("<11I", weights, rec_off + 0x2C * j, *vals)
        # trailing aux2 runs to the first block for the last record
        section_meta.append((base, nrec, group, entries, payload_start, block_off, section_end))
    weights_size = len(weights)
    struct.pack_into("<I", meta, 0x04, weights_size)

    # fix each record's aux2 end implicitly: the parser uses the next off0 or
    # the payload start; because we 64-byte aligned after aux2, the gap is
    # covered by the aux2 tensor (padding bytes are part of the last buffer).
    # Set weights[0x38]=XSK1 marker in the first section header.
    weights[0x38:0x3C] = b"XSK1"

    hdr = bytearray(HEADER_SIZE)
    hdr[0:16] = MAGIC
    return bytes(hdr) + bytes(meta) + bytes(weights)
