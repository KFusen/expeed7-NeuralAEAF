"""Z8AI v1 container and exact-integer reference inference engine.

The container is deliberately tiny and self describing:

    +--------------------+ 0
    | 64-byte header     |
    +--------------------+ 64
    | 48-byte layer[i]   | num_layers entries
    +--------------------+ 64 + 48*num_layers
    | payload            | weights / biases / multipliers / shifts
    +--------------------+ payload_off + payload_bytes

Every inference operation is integer-only.  There is no floating point in
pack(), unpack(), or infer_z8ai_ref().  Floating point appears only in the
training/export tooling that *chooses* the integer (mult, shift) pairs.

Tensor / weight layouts
-----------------------
* Activations are NHWC uint8/int8.
* CONV2D weights are int8 with layout [out_c][kh][kw][in_c].
* DWCONV2D weights are int8 with layout [out_c][kh][kw] (in_c == out_c).
* LINEAR weights are int8 with layout [out_c][0][0][in_c].
* bias is int32[out_c] (except GAP, which has no bias).
* mult is int32[out_c], shift is int32[out_c].

Rectangular kernels (Z8AI v1, ABI preserving)
---------------------------------------------
The 48-byte layer descriptor has a single ``uint16_t k`` field.  It is
reused for rectangular kernels without changing the ABI::

    kh = k & 0xFF
    kw = (k >> 8) ? ((k >> 8) & 0xFF) : kh

Square kernels are stored directly (``k = kh == kw``), so every historical
``k = 1/3/5/7`` model is bit-for-bit unchanged.  Rectangular kernels store
``k = (kw << 8) | kh`` (for example ``8 x 12`` is ``0x0C08``).  Both
dimensions are validated to lie in ``[1, 64]`` and the output spatial size
must remain at least one in each dimension.  GAP keeps ``k = 0`` and LINEAR
keeps ``k = 1``.

Requantisation is exactly::

    acc    = bias[oc] + sum((int32)q[ic] - in_zp) * (int32)w[oc,ic]
    scaled = round_shift_right((int64)acc * mult[oc], shift[oc]) + out_zp

`round_shift_right` rounds halfway values away from zero.  The last LINEAR
layer has flags bit 0 set ("Q12 output") and writes int32 values in Q12
(fixed point 1/4096); all preceding layers write int8 activations.
"""

from __future__ import annotations

import dataclasses
import struct
import zlib
from typing import Iterable, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAGIC = b"Z8AI"
VERSION = 1
HEADER_SIZE = 64
LAYER_SIZE = 48
HEADER_CRC_OFFSET = 60
MAX_LAYERS = 64
MAX_DIM = 4096
# Both kernel dimensions are limited to 64 so the backward-compatible
# (kw << 8) | kh encoding always fits in the uint16_t layer field.
MAX_KERNEL = 64

OP_CONV2D = 1
OP_DWCONV2D = 2
OP_GAP = 3
OP_LINEAR = 4

ACT_NONE = 0
ACT_RELU6_Q = 1

LAYER_FLAG_OUT_Q12 = 1 << 0

MODEL_KIND_BIRD_REFINE = 1
MODEL_KIND_LAND5 = 2
MODEL_KIND_FACE_VIP_DUAL = 3

MODEL_KIND_NAMES = {
    MODEL_KIND_BIRD_REFINE: "BIRD_REFINE",
    MODEL_KIND_LAND5: "LAND5",
    MODEL_KIND_FACE_VIP_DUAL: "FACE_VIP_DUAL",
}

OP_NAMES = {
    OP_CONV2D: "CONV2D",
    OP_DWCONV2D: "DWCONV2D",
    OP_GAP: "GAP",
    OP_LINEAR: "LINEAR",
}

# Header layout: 4s + 10H + 3I + 4i + 2H + 2I == 64 bytes.
_HEADER_STRUCT = struct.Struct("<4s10H3I4i2H2I")
# Layer layout: 8H + 2i + 6I == 48 bytes.
_LAYER_STRUCT = struct.Struct("<8H2i6I")

assert _HEADER_STRUCT.size == HEADER_SIZE
assert _LAYER_STRUCT.size == LAYER_SIZE


class Z8AIError(ValueError):
    """Raised for malformed Z8AI containers or invalid model parameters."""


# ---------------------------------------------------------------------------
# Backward-compatible rectangular kernel encoding
# ---------------------------------------------------------------------------


def decode_kernel(k: int) -> tuple[int, int]:
    """Decode the 16-bit ``k`` field into ``(kh, kw)``.

    Square kernels store ``kh`` directly (``k == kh == kw``).  A non-zero high
    byte switches to ``k = (kw << 8) | kh``.  ``k == 0`` decodes to ``(0, 0)``
    and is only meaningful for GAP.
    """
    value = int(k)
    if not 0 <= value <= 0xFFFF:
        raise Z8AIError(f"kernel field out of uint16 range: {value}")
    kh = value & 0xFF
    high = (value >> 8) & 0xFF
    kw = high if high else kh
    return kh, kw


def encode_kernel(kh: int, kw: int) -> int:
    """Encode ``(kh, kw)`` into the canonical 16-bit ``k`` field."""
    kh = int(kh)
    kw = int(kw)
    if not (1 <= kh <= MAX_KERNEL):
        raise Z8AIError(f"kernel height out of [1, {MAX_KERNEL}]: {kh}")
    if not (1 <= kw <= MAX_KERNEL):
        raise Z8AIError(f"kernel width out of [1, {MAX_KERNEL}]: {kw}")
    if kh == kw:
        return kh
    return (kw << 8) | kh


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Z8AIHeader:
    version: int = VERSION
    model_kind: int = MODEL_KIND_BIRD_REFINE
    in_w: int = 0
    in_h: int = 0
    in_c: int = 0
    num_layers: int = 0
    out_dim: int = 0
    head1_dim: int = 0
    head2_dim: int = 0
    flags: int = 0
    scratch_bytes: int = 0
    payload_bytes: int = 0
    payload_crc32: int = 0
    in_scale_q16: int = 257
    in_zp: int = -128
    out_scale_q16: int = 4096
    out_zp: int = 0
    header_crc32: int = 0

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class Z8AILayer:
    """One layer descriptor plus its (already integer) payload arrays."""

    op: int
    in_c: int
    out_c: int
    k: int
    stride: int
    pad: int
    activation: int
    in_zp: int
    out_zp: int
    weights: np.ndarray
    bias: np.ndarray
    mult: np.ndarray
    shift: np.ndarray
    flags: int = 0
    weight_off: int = 0
    weight_bytes: int = 0
    bias_off: int = 0
    bias_bytes: int = 0
    mult_off: int = 0
    shift_off: int = 0

    @property
    def out_q12(self) -> bool:
        return bool(self.flags & LAYER_FLAG_OUT_Q12)

    @property
    def kh(self) -> int:
        return decode_kernel(self.k)[0]

    @property
    def kw(self) -> int:
        return decode_kernel(self.k)[1]

    @property
    def op_name(self) -> str:
        return OP_NAMES.get(self.op, f"OP_{self.op}")


@dataclasses.dataclass
class Z8AIModel:
    header: Z8AIHeader
    layers: list[Z8AILayer]
    payload: bytes = b""
    raw: bytes = b""

    @property
    def model_kind(self) -> int:
        return self.header.model_kind

    @property
    def kind_name(self) -> str:
        return MODEL_KIND_NAMES.get(self.header.model_kind, str(self.header.model_kind))

    @property
    def out_dim(self) -> int:
        return self.header.out_dim

    @property
    def input_bytes(self) -> int:
        return self.header.in_w * self.header.in_h * self.header.in_c

    def summary(self) -> dict:
        return {
            "kind": self.kind_name,
            "model_kind": self.header.model_kind,
            "input": [self.header.in_w, self.header.in_h, self.header.in_c],
            "out_dim": self.header.out_dim,
            "head1_dim": self.header.head1_dim,
            "head2_dim": self.header.head2_dim,
            "num_layers": self.header.num_layers,
            "scratch_bytes": self.header.scratch_bytes,
            "payload_bytes": self.header.payload_bytes,
            "in_scale_q16": self.header.in_scale_q16,
            "in_zp": self.header.in_zp,
            "out_scale_q16": self.header.out_scale_q16,
            "out_zp": self.header.out_zp,
            "layers": [
                {
                    "op": layer.op_name,
                    "in_c": layer.in_c,
                    "out_c": layer.out_c,
                    "k": layer.k,
                    "kh": layer.kh,
                    "kw": layer.kw,
                    "stride": layer.stride,
                    "pad": layer.pad,
                    "activation": layer.activation,
                    "out_q12": layer.out_q12,
                    "in_zp": layer.in_zp,
                    "out_zp": layer.out_zp,
                    "weight_bytes": layer.weight_bytes,
                }
                for layer in self.layers
            ],
        }


@dataclasses.dataclass(frozen=True)
class LayerTrace:
    index: int
    op: int
    out_bytes: int
    checksum: int


@dataclasses.dataclass(frozen=True)
class Z8AIResult:
    output: np.ndarray
    layers: tuple[LayerTrace, ...]
    output_checksum: int
    scratch_bytes: int

    @property
    def out_dim(self) -> int:
        return int(self.output.size)


# ---------------------------------------------------------------------------
# Small integer helpers (shared semantics with the C engine)
# ---------------------------------------------------------------------------


def crc32(data: bytes | bytearray | memoryview) -> int:
    """IEEE CRC32, identical to zlib.crc32 and the C implementation."""
    return zlib.crc32(data) & 0xFFFFFFFF


def round_shift_right(value: int, shift: int) -> int:
    """Round an integer right shift halfway away from zero (deterministic)."""
    if shift <= 0:
        return int(value) << (-shift) if shift < 0 else int(value)
    if shift > 62:
        raise Z8AIError(f"shift {shift} out of supported range")
    half = 1 << (shift - 1)
    if value >= 0:
        return (int(value) + half) >> shift
    return -(((-int(value)) + half) >> shift)


def quantize_input_u8(value: int, in_scale_q16: int, in_zp: int) -> int:
    """Quantize one RGB byte using the exact integer input-quantisation rule.

    The float-domain convention is ``x = u8 / 255`` and
    ``scale = in_scale_q16 / 65536``.  Therefore::

        q = round(x / scale) + in_zp
          = round(u8 * 65536 / (255 * in_scale_q16)) + in_zp
    """
    if in_scale_q16 <= 0:
        raise Z8AIError("in_scale_q16 must be positive")
    den = 255 * in_scale_q16
    num = int(value) * 65536
    q = (num + den // 2) // den + in_zp
    if q < -128:
        return -128
    if q > 127:
        return 127
    return q


def _round_shift_array(values: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """Vectorised round-half-away-from-zero right shift."""
    values = np.asarray(values, dtype=np.int64)
    shifts = np.asarray(shifts, dtype=np.int64)
    safe = np.maximum(shifts, 1)
    half = np.left_shift(np.int64(1), safe - 1)
    positive = np.right_shift(values + half, safe)
    negative = -np.right_shift((-values) + half, safe)
    rounded = np.where(values >= 0, positive, negative)
    return np.where(shifts == 0, values, rounded)


def _saturate_int32(values: np.ndarray) -> np.ndarray:
    return np.clip(values, -(2**31), 2**31 - 1).astype(np.int32)


# ---------------------------------------------------------------------------
# Shape / validation helpers
# ---------------------------------------------------------------------------


def _out_spatial(size: int, k: int, stride: int, pad: int) -> int:
    return (size + 2 * pad - k) // stride + 1


def _expected_weight_elems(layer: Z8AILayer) -> int:
    kh, kw = decode_kernel(layer.k)
    if layer.op == OP_CONV2D:
        return layer.out_c * layer.in_c * kh * kw
    if layer.op == OP_DWCONV2D:
        return layer.out_c * kh * kw
    if layer.op == OP_GAP:
        return 0
    if layer.op == OP_LINEAR:
        return layer.out_c * layer.in_c
    raise Z8AIError(f"unknown op {layer.op}")


def _require_int8_zero_point(value: int, what: str) -> None:
    if not -128 <= int(value) <= 127:
        raise Z8AIError(f"{what} must be in [-128, 127], got {value}")


def _validate_layer_dims(layer: Z8AILayer) -> None:
    if layer.op not in OP_NAMES:
        raise Z8AIError(f"unknown layer op {layer.op}")
    if not 0 < layer.in_c <= 512:
        raise Z8AIError(f"in_c out of range: {layer.in_c}")
    if not 0 < layer.out_c <= 4096:
        raise Z8AIError(f"out_c out of range: {layer.out_c}")
    if layer.activation not in (ACT_NONE, ACT_RELU6_Q):
        raise Z8AIError(f"invalid activation {layer.activation}")
    if not 0 <= layer.flags <= LAYER_FLAG_OUT_Q12:
        raise Z8AIError(f"invalid layer flags 0x{layer.flags:x}")

    if layer.op in (OP_CONV2D, OP_DWCONV2D):
        kh, kw = decode_kernel(layer.k)
        if not (1 <= kh <= MAX_KERNEL):
            raise Z8AIError(f"kernel height out of range: {kh}")
        if not (1 <= kw <= MAX_KERNEL):
            raise Z8AIError(f"kernel width out of range: {kw}")
        if layer.k != encode_kernel(kh, kw):
            raise Z8AIError(
                f"non-canonical kernel encoding 0x{layer.k:04x} for {kh}x{kw}"
            )
        if not 1 <= layer.stride <= 4:
            raise Z8AIError(f"invalid stride {layer.stride}")
        if not 0 <= layer.pad <= MAX_KERNEL:
            raise Z8AIError(f"invalid pad {layer.pad}")
        if layer.op == OP_DWCONV2D and layer.in_c != layer.out_c:
            raise Z8AIError("DWCONV2D requires in_c == out_c")
    elif layer.op == OP_GAP:
        if layer.in_c != layer.out_c:
            raise Z8AIError("GAP requires in_c == out_c")
        if layer.k != 0 or layer.stride != 1 or layer.pad != 0:
            raise Z8AIError("GAP requires k=0 stride=1 pad=0")
    elif layer.op == OP_LINEAR:
        if layer.k != 1 or layer.stride != 1 or layer.pad != 0:
            raise Z8AIError("LINEAR requires k=1 stride=1 pad=0")

    _require_int8_zero_point(layer.in_zp, "in_zp")
    if not layer.out_q12:
        _require_int8_zero_point(layer.out_zp, "out_zp")


def required_scratch_bytes(header: Z8AIHeader, layers: Sequence[Z8AILayer]) -> int:
    """Two ping-pong buffers, each as large as the largest int8 tensor."""
    h, w, c = header.in_h, header.in_w, header.in_c
    max_tensor = h * w * c
    for layer in layers:
        if layer.out_q12:
            continue
        if layer.op in (OP_CONV2D, OP_DWCONV2D):
            kh, kw = decode_kernel(layer.k)
            oh = _out_spatial(h, kh, layer.stride, layer.pad)
            ow = _out_spatial(w, kw, layer.stride, layer.pad)
            h, w, c = oh, ow, layer.out_c
        elif layer.op == OP_GAP:
            h, w = 1, 1
        elif layer.op == OP_LINEAR:
            if h != 1 or w != 1:
                raise Z8AIError("LINEAR requires a 1x1 feature map")
            c = layer.out_c
        max_tensor = max(max_tensor, h * w * c)
    return 2 * max_tensor


def _validate_model(model: Z8AIModel, *, check_crc: bool = True) -> None:
    header = model.header
    if header.version != VERSION:
        raise Z8AIError(f"unsupported version {header.version}")
    if header.model_kind not in MODEL_KIND_NAMES:
        raise Z8AIError(f"unsupported model_kind {header.model_kind}")
    if header.flags != 0:
        raise Z8AIError(f"unsupported header flags 0x{header.flags:x}")
    if not 1 <= header.num_layers <= MAX_LAYERS:
        raise Z8AIError(f"num_layers out of range: {header.num_layers}")
    if len(model.layers) != header.num_layers:
        raise Z8AIError("layer count mismatch")
    if not (1 <= header.in_w <= MAX_DIM and 1 <= header.in_h <= MAX_DIM):
        raise Z8AIError("invalid input spatial dimensions")
    if not 1 <= header.in_c <= 512:
        raise Z8AIError("invalid input channel count")
    if not 1 <= header.out_dim <= MAX_DIM:
        raise Z8AIError("invalid out_dim")
    if header.in_scale_q16 <= 0 or header.out_scale_q16 <= 0:
        raise Z8AIError("quantisation scales must be positive")
    _require_int8_zero_point(header.in_zp, "header.in_zp")
    if header.head2_dim:
        if header.head1_dim + header.head2_dim != header.out_dim:
            raise Z8AIError("head1_dim + head2_dim must equal out_dim")
    elif header.head1_dim != header.out_dim:
        raise Z8AIError("head1_dim must equal out_dim when head2_dim == 0")
    if header.payload_bytes != len(model.payload):
        raise Z8AIError("payload length mismatch")
    if check_crc and crc32(model.payload) != header.payload_crc32:
        raise Z8AIError("payload CRC32 mismatch")

    h, w, c = header.in_h, header.in_w, header.in_c
    prev_out_zp = header.in_zp
    for index, layer in enumerate(model.layers):
        _validate_layer_dims(layer)
        if layer.in_c != c:
            raise Z8AIError(f"layer {index}: in_c {layer.in_c} != current {c}")
        if layer.in_zp != prev_out_zp:
            raise Z8AIError(f"layer {index}: in_zp does not match previous out_zp")
        if layer.op in (OP_CONV2D, OP_DWCONV2D):
            kh, kw = decode_kernel(layer.k)
            oh = _out_spatial(h, kh, layer.stride, layer.pad)
            ow = _out_spatial(w, kw, layer.stride, layer.pad)
            if oh <= 0 or ow <= 0:
                raise Z8AIError(f"layer {index}: empty output {oh}x{ow}")
            h, w, c = oh, ow, layer.out_c
        elif layer.op == OP_GAP:
            h, w, c = 1, 1, layer.out_c
        elif layer.op == OP_LINEAR:
            if h != 1 or w != 1:
                raise Z8AIError(f"layer {index}: LINEAR requires 1x1 input")
            h, w, c = 1, 1, layer.out_c

        if len(layer.weights.shape) == 0:
            weight_elems = 0
        else:
            weight_elems = int(layer.weights.size)
        if weight_elems != _expected_weight_elems(layer):
            raise Z8AIError(
                f"layer {index}: weight count {weight_elems} != "
                f"{_expected_weight_elems(layer)}"
            )
        if layer.weight_bytes != weight_elems:
            raise Z8AIError(f"layer {index}: weight_bytes mismatch")
        if layer.op == OP_GAP:
            if layer.bias_bytes != 0 or layer.bias.size != 0:
                raise Z8AIError(f"layer {index}: GAP must not have a bias")
        else:
            if layer.bias.size != layer.out_c or layer.bias_bytes != layer.out_c * 4:
                raise Z8AIError(f"layer {index}: bias length mismatch")
        if layer.mult.size != layer.out_c or layer.shift.size != layer.out_c:
            raise Z8AIError(f"layer {index}: mult/shift length mismatch")
        if np.any(layer.mult <= 0):
            raise Z8AIError(f"layer {index}: non-positive multiplier")
        if np.any(layer.shift < 0) or np.any(layer.shift > 62):
            raise Z8AIError(f"layer {index}: shift outside [0, 62]")

        # Payload bounds and 4-byte alignment of every int32 array.
        if layer.weight_bytes:
            if layer.weight_off + layer.weight_bytes > header.payload_bytes:
                raise Z8AIError(f"layer {index}: weight payload out of bounds")
            if layer.weight_off % 4:
                raise Z8AIError(f"layer {index}: unaligned weight payload")
        if layer.bias_bytes:
            if layer.bias_off + layer.bias_bytes > header.payload_bytes:
                raise Z8AIError(f"layer {index}: bias payload out of bounds")
            if layer.bias_off % 4:
                raise Z8AIError(f"layer {index}: unaligned bias payload")
        for name, off, nbytes in (
            ("mult", layer.mult_off, layer.out_c * 4),
            ("shift", layer.shift_off, layer.out_c * 4),
        ):
            if off + nbytes > header.payload_bytes:
                raise Z8AIError(f"layer {index}: {name} payload out of bounds")
            if off % 4:
                raise Z8AIError(f"layer {index}: unaligned {name} payload")

        prev_out_zp = layer.out_zp
        if index < len(model.layers) - 1 and layer.out_q12:
            raise Z8AIError("only the final layer may emit Q12")
        if index == len(model.layers) - 1:
            if layer.op != OP_LINEAR:
                raise Z8AIError("final layer must be LINEAR")
            if not layer.out_q12:
                raise Z8AIError("final layer must emit Q12")
            if layer.out_c != header.out_dim:
                raise Z8AIError("final layer out_c must equal out_dim")
        elif layer.out_q12:
            raise Z8AIError("non-final Q12 layer")

    required = required_scratch_bytes(header, model.layers)
    if header.scratch_bytes != required:
        raise Z8AIError(
            f"scratch_bytes {header.scratch_bytes} != required {required}"
        )


# ---------------------------------------------------------------------------
# Pack / unpack
# ---------------------------------------------------------------------------


def _align4(value: int) -> int:
    return (value + 3) & ~3


def _empty_i32() -> np.ndarray:
    return np.asarray([], dtype=np.int32)


def _normalise_layer(layer: Z8AILayer) -> Z8AILayer:
    """Normalise array dtypes/orders and canonicalise the kernel encoding."""
    w = np.asarray(layer.weights)
    b = np.asarray(layer.bias)
    m = np.asarray(layer.mult)
    s = np.asarray(layer.shift)
    k = int(layer.k)
    if layer.op == OP_GAP:
        w = np.zeros((0,), dtype=np.int8)
        b = _empty_i32()
        k = 0
    else:
        w = np.ascontiguousarray(w, dtype=np.int8)
        b = np.ascontiguousarray(b, dtype=np.int32)
    m = np.ascontiguousarray(m, dtype=np.int32).reshape(-1)
    s = np.ascontiguousarray(s, dtype=np.int32).reshape(-1)
    if layer.op == OP_LINEAR:
        w = w.reshape(layer.out_c, 1, 1, layer.in_c)
        k = 1
    elif layer.op == OP_CONV2D:
        kh, kw = decode_kernel(k)
        k = encode_kernel(kh, kw)
        w = w.reshape(layer.out_c, kh, kw, layer.in_c)
    elif layer.op == OP_DWCONV2D:
        kh, kw = decode_kernel(k)
        k = encode_kernel(kh, kw)
        w = w.reshape(layer.out_c, kh, kw)
    return dataclasses.replace(
        layer,
        k=k,
        weights=w,
        bias=b,
        mult=m,
        shift=s,
        weight_bytes=int(w.size),
        bias_bytes=int(b.size * 4),
    )


def pack_z8ai(
    *,
    model_kind: int,
    in_w: int,
    in_h: int,
    in_c: int,
    layers: Iterable[Z8AILayer],
    out_dim: int | None = None,
    head1_dim: int | None = None,
    head2_dim: int = 0,
    in_scale_q16: int = 257,
    in_zp: int = -128,
    out_scale_q16: int = 4096,
    out_zp: int = 0,
    flags: int = 0,
) -> bytes:
    """Pack a Z8AI v1 model.  All arrays must already be quantised."""
    normalised = [_normalise_layer(layer) for layer in layers]
    if not normalised:
        raise Z8AIError("model must contain at least one layer")
    if out_dim is None:
        out_dim = normalised[-1].out_c
    if head1_dim is None:
        head1_dim = out_dim

    payload = bytearray()

    def add_bytes(data: bytes) -> int:
        while len(payload) % 4:
            payload.append(0)
        offset = len(payload)
        payload.extend(data)
        return offset

    for layer in normalised:
        if layer.weight_bytes:
            layer.weight_off = add_bytes(layer.weights.tobytes(order="C"))
        else:
            layer.weight_off = 0
        if layer.bias_bytes:
            layer.bias_off = add_bytes(layer.bias.astype("<i4", copy=False).tobytes())
        else:
            layer.bias_off = 0
        layer.mult_off = add_bytes(layer.mult.astype("<i4", copy=False).tobytes())
        layer.shift_off = add_bytes(layer.shift.astype("<i4", copy=False).tobytes())
    while len(payload) % 4:
        payload.append(0)
    payload_bytes = bytes(payload)

    header = Z8AIHeader(
        version=VERSION,
        model_kind=int(model_kind),
        in_w=int(in_w),
        in_h=int(in_h),
        in_c=int(in_c),
        num_layers=len(normalised),
        out_dim=int(out_dim),
        head1_dim=int(head1_dim),
        head2_dim=int(head2_dim),
        flags=int(flags),
        scratch_bytes=required_scratch_bytes(
            Z8AIHeader(in_w=in_w, in_h=in_h, in_c=in_c), normalised
        ),
        payload_bytes=len(payload_bytes),
        payload_crc32=crc32(payload_bytes),
        in_scale_q16=int(in_scale_q16),
        in_zp=int(in_zp),
        out_scale_q16=int(out_scale_q16),
        out_zp=int(out_zp),
        header_crc32=0,
    )

    header60 = _HEADER_STRUCT.pack(
        MAGIC,
        header.version,
        header.model_kind,
        header.in_w,
        header.in_h,
        header.in_c,
        header.num_layers,
        header.out_dim,
        header.head1_dim,
        header.head2_dim,
        header.flags,
        header.scratch_bytes,
        header.payload_bytes,
        header.payload_crc32,
        header.in_scale_q16,
        header.in_zp,
        header.out_scale_q16,
        header.out_zp,
        0,
        0,
        0,
        0,
    )[:HEADER_CRC_OFFSET]
    header.header_crc32 = crc32(header60)

    table = bytearray()
    for layer in normalised:
        table += _LAYER_STRUCT.pack(
            layer.op,
            layer.in_c,
            layer.out_c,
            layer.k,
            layer.stride,
            layer.pad,
            layer.activation,
            layer.flags,
            layer.in_zp,
            layer.out_zp,
            layer.weight_off,
            layer.weight_bytes,
            layer.bias_off,
            layer.bias_bytes,
            layer.mult_off,
            layer.shift_off,
        )

    full_header = header60 + struct.pack("<I", header.header_crc32)
    assert len(full_header) == HEADER_SIZE

    model = Z8AIModel(
        header=header,
        layers=normalised,
        payload=payload_bytes,
        raw=full_header + bytes(table) + payload_bytes,
    )
    _validate_model(model, check_crc=False)
    return model.raw


def _read_header(data: bytes) -> Z8AIHeader:
    if len(data) < HEADER_SIZE:
        raise Z8AIError(f"file too short for Z8AI header: {len(data)}")
    values = _HEADER_STRUCT.unpack_from(data, 0)
    names = (
        "magic",
        "version",
        "model_kind",
        "in_w",
        "in_h",
        "in_c",
        "num_layers",
        "out_dim",
        "head1_dim",
        "head2_dim",
        "flags",
        "scratch_bytes",
        "payload_bytes",
        "payload_crc32",
        "in_scale_q16",
        "in_zp",
        "out_scale_q16",
        "out_zp",
        "reserved16",
        "reserved16b",
        "reserved32",
        "header_crc32",
    )
    raw = dict(zip(names, values))
    if raw["magic"] != MAGIC:
        raise Z8AIError(f"bad magic {raw['magic']!r}")
    expected_crc = crc32(data[:HEADER_CRC_OFFSET])
    if raw["header_crc32"] != expected_crc:
        raise Z8AIError(
            f"header CRC32 mismatch: stored 0x{raw['header_crc32']:08x}, "
            f"computed 0x{expected_crc:08x}"
        )
    return Z8AIHeader(
        version=raw["version"],
        model_kind=raw["model_kind"],
        in_w=raw["in_w"],
        in_h=raw["in_h"],
        in_c=raw["in_c"],
        num_layers=raw["num_layers"],
        out_dim=raw["out_dim"],
        head1_dim=raw["head1_dim"],
        head2_dim=raw["head2_dim"],
        flags=raw["flags"],
        scratch_bytes=raw["scratch_bytes"],
        payload_bytes=raw["payload_bytes"],
        payload_crc32=raw["payload_crc32"],
        in_scale_q16=raw["in_scale_q16"],
        in_zp=raw["in_zp"],
        out_scale_q16=raw["out_scale_q16"],
        out_zp=raw["out_zp"],
        header_crc32=raw["header_crc32"],
    )


def unpack_z8ai(model_bytes: bytes | bytearray | memoryview) -> Z8AIModel:
    """Parse and fully validate a Z8AI v1 container."""
    data = bytes(model_bytes)
    header = _read_header(data)
    if not 1 <= header.num_layers <= MAX_LAYERS:
        raise Z8AIError(f"num_layers out of range: {header.num_layers}")
    payload_off = HEADER_SIZE + header.num_layers * LAYER_SIZE
    if payload_off + header.payload_bytes != len(data):
        raise Z8AIError(
            f"file length {len(data)} != expected "
            f"{payload_off + header.payload_bytes}"
        )
    payload = data[payload_off:]
    if crc32(payload) != header.payload_crc32:
        raise Z8AIError("payload CRC32 mismatch")

    layers: list[Z8AILayer] = []
    for index in range(header.num_layers):
        values = _LAYER_STRUCT.unpack_from(data, HEADER_SIZE + index * LAYER_SIZE)
        (
            op,
            in_c,
            out_c,
            k,
            stride,
            pad,
            activation,
            flags,
            in_zp,
            out_zp,
            weight_off,
            weight_bytes,
            bias_off,
            bias_bytes,
            mult_off,
            shift_off,
        ) = values

        def slice_payload(off: int, nbytes: int) -> bytes:
            if off + nbytes > len(payload):
                raise Z8AIError(f"layer {index}: payload slice out of bounds")
            return payload[off : off + nbytes]

        weight_data = slice_payload(weight_off, weight_bytes) if weight_bytes else b""
        bias_data = slice_payload(bias_off, bias_bytes) if bias_bytes else b""
        mult_data = slice_payload(mult_off, out_c * 4)
        shift_data = slice_payload(shift_off, out_c * 4)

        if op == OP_CONV2D:
            kh, kw = decode_kernel(k)
            if not (1 <= kh <= MAX_KERNEL and 1 <= kw <= MAX_KERNEL):
                raise Z8AIError(
                    f"layer {index}: invalid kernel encoding 0x{k:04x} "
                    f"({kh}x{kw})"
                )
            shape = (out_c, kh, kw, in_c)
        elif op == OP_DWCONV2D:
            kh, kw = decode_kernel(k)
            if not (1 <= kh <= MAX_KERNEL and 1 <= kw <= MAX_KERNEL):
                raise Z8AIError(
                    f"layer {index}: invalid kernel encoding 0x{k:04x} "
                    f"({kh}x{kw})"
                )
            shape = (out_c, kh, kw)
        elif op == OP_GAP:
            shape = (0,)
        elif op == OP_LINEAR:
            shape = (out_c, 1, 1, in_c)
        else:
            raise Z8AIError(f"layer {index}: unknown op {op}")

        if shape != (0,) and int(np.prod(shape)) != weight_bytes:
            raise Z8AIError(
                f"layer {index}: weight_bytes {weight_bytes} does not match "
                f"shape {shape}"
            )

        layers.append(
            Z8AILayer(
                op=op,
                in_c=in_c,
                out_c=out_c,
                k=k,
                stride=stride,
                pad=pad,
                activation=activation,
                in_zp=in_zp,
                out_zp=out_zp,
                weights=np.frombuffer(weight_data, dtype=np.int8).reshape(shape).copy(),
                bias=np.frombuffer(bias_data, dtype="<i4").astype(np.int32, copy=True),
                mult=np.frombuffer(mult_data, dtype="<i4").astype(np.int32, copy=True),
                shift=np.frombuffer(shift_data, dtype="<i4").astype(np.int32, copy=True),
                flags=flags,
                weight_off=weight_off,
                weight_bytes=weight_bytes,
                bias_off=bias_off,
                bias_bytes=bias_bytes,
                mult_off=mult_off,
                shift_off=shift_off,
            )
        )

    model = Z8AIModel(header=header, layers=layers, payload=payload, raw=data)
    _validate_model(model, check_crc=False)
    return model


# ---------------------------------------------------------------------------
# Exact integer reference inference
# ---------------------------------------------------------------------------


def _input_to_array(rgb_u8_nhwc, in_h: int, in_w: int, in_c: int) -> np.ndarray:
    if isinstance(rgb_u8_nhwc, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(rgb_u8_nhwc, dtype=np.uint8)
        if arr.size != in_h * in_w * in_c:
            raise Z8AIError(
                f"input byte count {arr.size} != {in_h * in_w * in_c}"
            )
        return arr.reshape(in_h, in_w, in_c)
    arr = np.asarray(rgb_u8_nhwc)
    if arr.ndim == 4:
        if arr.shape[0] != 1:
            raise Z8AIError("reference engine accepts a single NHWC image")
        arr = arr[0]
    if arr.ndim != 3 or arr.shape != (in_h, in_w, in_c):
        raise Z8AIError(
            f"expected NHWC input {(in_h, in_w, in_c)}, got {arr.shape}"
        )
    if arr.dtype != np.uint8:
        if not np.issubdtype(arr.dtype, np.integer):
            raise Z8AIError("input tensor must be integer uint8 RGB")
        if arr.min() < 0 or arr.max() > 255:
            raise Z8AIError("input tensor values must be in [0, 255]")
        arr = arr.astype(np.uint8)
    return np.ascontiguousarray(arr)


def _quantize_input_array(
    rgb: np.ndarray, in_scale_q16: int, in_zp: int
) -> np.ndarray:
    if in_scale_q16 <= 0:
        raise Z8AIError("in_scale_q16 must be positive")
    den = 255 * in_scale_q16
    num = rgb.astype(np.int64) * 65536
    q = (num + den // 2) // den + in_zp
    return np.clip(q, -128, 127)


def _conv_layer(q: np.ndarray, layer: Z8AILayer) -> np.ndarray:
    h, w, c = q.shape
    kh, kw = layer.kh, layer.kw
    oh = _out_spatial(h, kh, layer.stride, layer.pad)
    ow = _out_spatial(w, kw, layer.stride, layer.pad)
    # Centre the activations once: zero padding then naturally contributes
    # (in_zp - in_zp) == 0 to every dot product.
    centred = q - int(layer.in_zp)
    padded = np.zeros(
        (h + 2 * layer.pad, w + 2 * layer.pad, c),
        dtype=np.int64,
    )
    if layer.pad:
        padded[layer.pad : layer.pad + h, layer.pad : layer.pad + w, :] = centred
    else:
        padded[:] = centred
    out = np.zeros((oh, ow, layer.out_c), dtype=np.int64)
    weights = layer.weights
    for i in range(kh):
        for j in range(kw):
            patch = padded[
                i : i + (oh - 1) * layer.stride + 1 : layer.stride,
                j : j + (ow - 1) * layer.stride + 1 : layer.stride,
                :,
            ]
            wmat = weights[:, i, j, :].astype(np.int64)  # [out_c, in_c]
            out += (patch.reshape(-1, c) @ wmat.T).reshape(oh, ow, -1)
    out += layer.bias.astype(np.int64).reshape(1, 1, -1)
    scaled = _round_shift_array(out * layer.mult.astype(np.int64), layer.shift)
    scaled += layer.out_zp
    return _finish_activation(scaled, layer)


def _dwconv_layer(q: np.ndarray, layer: Z8AILayer) -> np.ndarray:
    h, w, c = q.shape
    kh, kw = layer.kh, layer.kw
    oh = _out_spatial(h, kh, layer.stride, layer.pad)
    ow = _out_spatial(w, kw, layer.stride, layer.pad)
    centred = q - int(layer.in_zp)
    padded = np.zeros(
        (h + 2 * layer.pad, w + 2 * layer.pad, c),
        dtype=np.int64,
    )
    if layer.pad:
        padded[layer.pad : layer.pad + h, layer.pad : layer.pad + w, :] = centred
    else:
        padded[:] = centred
    out = np.zeros((oh, ow, c), dtype=np.int64)
    weights = layer.weights.astype(np.int64)
    for i in range(kh):
        for j in range(kw):
            patch = padded[
                i : i + (oh - 1) * layer.stride + 1 : layer.stride,
                j : j + (ow - 1) * layer.stride + 1 : layer.stride,
                :,
            ]
            out += patch * weights[:, i, j].reshape(1, 1, -1)
    out += layer.bias.astype(np.int64).reshape(1, 1, -1)
    scaled = _round_shift_array(out * layer.mult.astype(np.int64), layer.shift)
    scaled += layer.out_zp
    return _finish_activation(scaled, layer)


def _finish_activation(scaled: np.ndarray, layer: Z8AILayer) -> np.ndarray:
    if layer.out_q12:
        return _saturate_int32(scaled).astype(np.int64)
    if layer.activation == ACT_RELU6_Q:
        scaled = np.maximum(scaled, layer.out_zp)
    return np.clip(scaled, -128, 127).astype(np.int64)


def _gap_layer(q: np.ndarray, layer: Z8AILayer) -> np.ndarray:
    h, w, c = q.shape
    acc = q.sum(axis=(0, 1), dtype=np.int64) - int(layer.in_zp) * h * w
    scaled = _round_shift_array(acc * layer.mult.astype(np.int64), layer.shift)
    scaled += layer.out_zp
    return _finish_activation(scaled.reshape(1, 1, c), layer)


def _linear_layer(q: np.ndarray, layer: Z8AILayer) -> np.ndarray:
    features = q.reshape(-1).astype(np.int64)
    if features.size != layer.in_c:
        raise Z8AIError("LINEAR input size mismatch")
    wmat = layer.weights.reshape(layer.out_c, layer.in_c).astype(np.int64)
    acc = wmat @ features + layer.bias.astype(np.int64)
    scaled = _round_shift_array(acc * layer.mult.astype(np.int64), layer.shift)
    scaled += layer.out_zp
    if layer.out_q12:
        return _saturate_int32(scaled).astype(np.int64)
    return _finish_activation(scaled, layer)


def _trace_for_output(index: int, layer: Z8AILayer, output: np.ndarray) -> LayerTrace:
    if layer.out_q12:
        payload = output.astype("<i4").tobytes()
        out_bytes = int(output.size * 4)
    else:
        payload = output.astype(np.int8).tobytes()
        out_bytes = int(output.size)
    return LayerTrace(
        index=index,
        op=layer.op,
        out_bytes=out_bytes,
        checksum=crc32(payload),
    )


def infer_z8ai_ref(model_bytes, rgb_u8_nhwc) -> Z8AIResult:
    """Run an exact int64 reference forward pass over a Z8AI model.

    Parameters
    ----------
    model_bytes:
        Raw ``.z8ai`` file.
    rgb_u8_nhwc:
        ``uint8`` array shaped ``(H, W, 3)`` or ``(1, H, W, 3)`` (or a flat
        bytes-like object) in NHWC RGB order.

    Returns
    -------
    Z8AIResult
        ``output`` is ``int32[out_dim]`` in Q12, ``layers`` contains the
        per-layer output byte count and CRC32 checksum.
    """
    model = (
        model_bytes
        if isinstance(model_bytes, Z8AIModel)
        else unpack_z8ai(model_bytes)
    )
    header = model.header
    rgb = _input_to_array(rgb_u8_nhwc, header.in_h, header.in_w, header.in_c)
    q = _quantize_input_array(rgb, header.in_scale_q16, header.in_zp)

    traces: list[LayerTrace] = []
    result: np.ndarray | None = None
    for index, layer in enumerate(model.layers):
        if layer.op == OP_CONV2D:
            q = _conv_layer(q, layer)
        elif layer.op == OP_DWCONV2D:
            q = _dwconv_layer(q, layer)
        elif layer.op == OP_GAP:
            q = _gap_layer(q, layer)
        elif layer.op == OP_LINEAR:
            result = _linear_layer(q, layer)
            q = result.reshape(1, 1, -1)
        else:  # pragma: no cover - validation rejects this
            raise Z8AIError(f"unsupported op {layer.op}")
        traces.append(_trace_for_output(index, layer, q))

    if result is None:
        raise Z8AIError("model produced no int32 output")
    output = _saturate_int32(result.reshape(-1))
    output_checksum = crc32(output.astype("<i4").tobytes())
    return Z8AIResult(
        output=output,
        layers=tuple(traces),
        output_checksum=output_checksum,
        scratch_bytes=header.scratch_bytes,
    )


def infer_q12_output(model_bytes, rgb_u8_nhwc) -> np.ndarray:
    """Convenience wrapper returning only the int32 Q12 output."""
    return infer_z8ai_ref(model_bytes, rgb_u8_nhwc).output


__all__ = [
    "ACT_NONE",
    "ACT_RELU6_Q",
    "HEADER_SIZE",
    "LAYER_FLAG_OUT_Q12",
    "LAYER_SIZE",
    "MAGIC",
    "MAX_KERNEL",
    "MAX_LAYERS",
    "MODEL_KIND_BIRD_REFINE",
    "MODEL_KIND_FACE_VIP_DUAL",
    "MODEL_KIND_LAND5",
    "MODEL_KIND_NAMES",
    "OP_CONV2D",
    "OP_DWCONV2D",
    "OP_GAP",
    "OP_LINEAR",
    "OP_NAMES",
    "LayerTrace",
    "Z8AIError",
    "Z8AIHeader",
    "Z8AILayer",
    "Z8AIModel",
    "Z8AIResult",
    "VERSION",
    "crc32",
    "decode_kernel",
    "encode_kernel",
    "infer_q12_output",
    "infer_z8ai_ref",
    "pack_z8ai",
    "quantize_input_u8",
    "required_scratch_bytes",
    "round_shift_right",
    "unpack_z8ai",
]
