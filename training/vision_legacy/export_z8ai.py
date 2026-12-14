"""Export folded / QAT PyTorch models to the Z8AI v1 integer container.

Quantisation recipe
-------------------
* input: uint8 RGB / 255, asymmetric int8 (scale = 1/255, zp = -128)
* weights: symmetric per-output-channel int8
* bias: int32, folded into the accumulator domain
* hidden activations: per-tensor affine int8 with zero point 0; ReLU6 layers
  are unsigned clamp(0, 127), the final GDConv is symmetric signed
  clamp(-127, 127) with ``ACT_NONE``
* requantisation: exact integer ``(mult, shift)`` pairs, ``mult`` normalised
  to roughly 2^30 for high precision
* final LINEAR: per-channel int32 Q12 output (no output saturation to int8)

The final pooling stage is a rectangular Global Depthwise Convolution
(``DWCONV2D``, kernel ``(feat_h, feat_w)``, stride 1, pad 0, groups C,
``ACT_NONE``).  It is exported with the backward-compatible rectangular
kernel encoding documented in ``z8ai_format.py``.

The exporter also runs the pure-integer reference engine on calibration
samples and reports max/mean absolute error against the folded FP32 model.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import pathlib
import sys
from typing import Iterable, Sequence

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selftrain.format.z8ai_format import (  # noqa: E402
    ACT_NONE,
    ACT_RELU6_Q,
    LAYER_FLAG_OUT_Q12,
    OP_CONV2D,
    OP_DWCONV2D,
    OP_GAP,
    OP_LINEAR,
    Z8AILayer,
    Z8AIError,
    crc32,
    decode_kernel,
    encode_kernel,
    infer_z8ai_ref,
    pack_z8ai,
    unpack_z8ai,
)
from selftrain.train.models import (  # noqa: E402
    MODEL_SPECS,
    ModelSpec,
    Z8Backbone,
    build_model,
    count_macs,
    count_params,
)

INPUT_SCALE_Q16 = 257  # round(65536 / 255)
INPUT_ZP = -128
Q12_SCALE = 4096.0
# Avoid pathological multipliers if a calibration batch makes one layer
# (nearly) dead.  A 1e-4 maximum is still far below useful activation ranges.
MIN_ACTIVATION_SCALE = 1.0e-4 / 127.0


class ExportError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Small numeric helpers (floating point is allowed here, never at inference)
# ---------------------------------------------------------------------------


def _round_half_away(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.sign(values) * np.floor(np.abs(values) + 0.5)


def _mult_shift(ratio: float) -> tuple[int, int]:
    """Return positive int32 (mult, shift) approximating ``ratio``.

    ``round_shift(acc * mult, shift) == round(acc * ratio)`` to within one
    integer LSB over the useful accumulator range.  The mantissa is kept near
    2^30, giving ~30 bits of relative precision.
    """
    ratio = float(ratio)
    if not math.isfinite(ratio) or ratio <= 0.0:
        raise ExportError(f"invalid requantisation ratio {ratio!r}")
    target = float(1 << 30)
    shift = int(round(math.log2(target / ratio)))
    shift = max(-31, min(62, shift))
    mult = int(round(ratio * (2.0**shift)))
    while mult >= (1 << 31) and shift > -31:
        shift -= 1
        mult = int(round(ratio * (2.0**shift)))
    while mult < (1 << 29) and shift < 62:
        shift += 1
        mult = int(round(ratio * (2.0**shift)))
    mult = max(1, min(mult, (1 << 31) - 1))
    if shift < 0:
        raise ExportError(
            f"requantisation ratio {ratio:.6g} exceeds supported shift range"
        )
    if shift > 62:
        raise ExportError(f"requantisation ratio {ratio:.6g} is too small")
    return mult, shift


def _as_tensor_input(batch) -> torch.Tensor:
    if isinstance(batch, (tuple, list)):
        batch = batch[0]
    elif isinstance(batch, dict):
        batch = batch.get("image", batch.get("x"))
    if not isinstance(batch, torch.Tensor):
        raise ExportError("calibration batches must contain torch tensors")
    if batch.ndim == 3:
        batch = batch.unsqueeze(0)
    if batch.ndim != 4 or batch.shape[1] != 3:
        raise ExportError(f"expected NCHW RGB calibration tensor, got {batch.shape}")
    return batch.detach().float().cpu()


@torch.no_grad()
def calibrate(
    model: Z8Backbone, batches: Sequence[torch.Tensor], device: torch.device
) -> tuple[list[float], float, float, tuple[int, int]]:
    """Run the folded FP32 model and collect activation absolute maxima.

    For ReLU6 blocks the maximum equals the absolute maximum, so one code
    path covers both unsigned and signed activation ranges.  The optional
    post-GDConv 1x1 ReLU6 neck is calibrated separately.
    """
    model.eval()
    model.set_qat(False)
    n_blocks = len(model.blocks)
    maxima = [0.0] * n_blocks
    gdconv_max = 0.0
    neck_max = 0.0
    last_hw = (0, 0)
    seen = False

    for batch in batches:
        x = _as_tensor_input(batch).to(device)
        seen = True
        y = x
        for i, block in enumerate(model.blocks):
            y = block(y)
            value = float(y.detach().abs().amax().item())
            if value > maxima[i]:
                maxima[i] = value
        last_hw = (int(y.shape[2]), int(y.shape[3]))
        pooled = model.gdconv(y)
        value = float(pooled.detach().abs().amax().item())
        if value > gdconv_max:
            gdconv_max = value
        if model.neck is not None:
            necked = model.neck(pooled)
            value = float(necked.detach().abs().amax().item())
            if value > neck_max:
                neck_max = value

    if not seen:
        raise ExportError("no calibration data supplied")
    return maxima, gdconv_max, neck_max, last_hw


# ---------------------------------------------------------------------------
# Layer construction
# ---------------------------------------------------------------------------


def _quantise_weight_channelwise(
    weight: torch.Tensor, is_depthwise: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Return (int8 weights in Z8AI layout, per-channel float scales)."""
    w = weight.detach().cpu().numpy().astype(np.float64)
    out_c = w.shape[0]
    if is_depthwise:
        if w.ndim != 4 or w.shape[1] != 1:
            raise ExportError(f"bad depthwise weight shape {w.shape}")
        flat = w.reshape(out_c, -1)
        layout = w.reshape(out_c, w.shape[2], w.shape[3])
        max_abs = np.max(np.abs(flat), axis=1)
        scales = np.maximum(max_abs / 127.0, 1.0e-8)
        q = _round_half_away(layout / scales[:, None, None])
    else:
        # PyTorch [oc, ic, kh, kw] -> Z8AI [oc, kh, kw, ic]
        layout = np.transpose(w, (0, 2, 3, 1))
        flat = layout.reshape(out_c, -1)
        max_abs = np.max(np.abs(flat), axis=1)
        scales = np.maximum(max_abs / 127.0, 1.0e-8)
        q = _round_half_away(layout / scales[:, None, None, None])
    return np.clip(q, -127.0, 127.0).astype(np.int8), scales


def _int32_bias(bias: torch.Tensor, s_in: float, s_w: np.ndarray) -> np.ndarray:
    b = bias.detach().cpu().numpy().astype(np.float64)
    denom = s_in * s_w
    if np.any(denom <= 0):
        raise ExportError("non-positive bias quantisation denominator")
    q = _round_half_away(b / denom)
    limit = float((1 << 31) - 1)
    if np.any(np.abs(q) > limit):
        raise ExportError(
            "bias does not fit int32 after quantisation; adjust weight scale"
        )
    return q.astype(np.int32)


def _make_layer(
    op: int,
    in_c: int,
    out_c: int,
    k: int,
    stride: int,
    pad: int,
    activation: int,
    in_zp: int,
    out_zp: int,
    weights: np.ndarray,
    bias: np.ndarray,
    mult: np.ndarray,
    shift: np.ndarray,
    flags: int = 0,
) -> Z8AILayer:
    return Z8AILayer(
        op=op,
        in_c=in_c,
        out_c=out_c,
        k=k,
        stride=stride,
        pad=pad,
        activation=activation,
        in_zp=in_zp,
        out_zp=out_zp,
        weights=np.ascontiguousarray(weights, dtype=np.int8),
        bias=np.ascontiguousarray(bias, dtype=np.int32),
        mult=np.ascontiguousarray(mult, dtype=np.int32),
        shift=np.ascontiguousarray(shift, dtype=np.int32),
        flags=flags,
    )


def build_layers(
    model: Z8Backbone,
    spec: ModelSpec,
    activation_maxima: Sequence[float],
    gdconv_max: float,
    gdconv_hw: tuple[int, int],
    neck_max: float = 0.0,
) -> tuple[list[Z8AILayer], dict]:
    """Quantise a folded FP32 model into exact integer layers."""
    model.eval()
    if len(activation_maxima) != len(model.blocks):
        raise ExportError("activation calibration length mismatch")

    layers: list[Z8AILayer] = []
    s_in = 1.0 / 255.0
    in_zp = INPUT_ZP
    channel_scales: list[float] = []

    for index, (block, amax) in enumerate(zip(model.blocks, activation_maxima)):
        s_out = max(float(amax), 0.0) / 127.0
        s_out = max(s_out, MIN_ACTIVATION_SCALE)
        channel_scales.append(s_out)
        weights, s_w = _quantise_weight_channelwise(
            block.conv.weight, block.is_depthwise
        )
        bias = _int32_bias(block.conv.bias, s_in, s_w)
        ratios = s_in * s_w / s_out
        pairs = [_mult_shift(float(r)) for r in ratios]
        mult = np.asarray([p[0] for p in pairs], dtype=np.int32)
        shift = np.asarray([p[1] for p in pairs], dtype=np.int32)
        op = OP_DWCONV2D if block.is_depthwise else OP_CONV2D
        layers.append(
            _make_layer(
                op=op,
                in_c=block.in_c,
                out_c=block.out_c,
                k=encode_kernel(block.kh, block.kw),
                stride=block.stride,
                pad=block.pad,
                activation=ACT_RELU6_Q if block.use_act else ACT_NONE,
                in_zp=in_zp,
                out_zp=0,
                weights=weights,
                bias=bias,
                mult=mult,
                shift=shift,
            )
        )
        s_in = s_out
        in_zp = 0

    # ---- rectangular GDConv (full-map depthwise, no activation) ---------
    gd = model.gdconv
    out_c = model.channels
    if not gd.is_depthwise or gd.groups != out_c:
        raise ExportError("GDConv must be a channel-wise depthwise convolution")
    h, w = gdconv_hw
    if (h, w) != (gd.kh, gd.kw):
        raise ExportError(
            f"GDConv kernel {gd.kh}x{gd.kw} does not match feature map {h}x{w}"
        )
    gd_scale = max(float(gdconv_max), 0.0) / 127.0
    gd_scale = max(gd_scale, MIN_ACTIVATION_SCALE)
    weights, s_w = _quantise_weight_channelwise(gd.conv.weight, gd.is_depthwise)
    bias = _int32_bias(gd.conv.bias, s_in, s_w)
    gd_ratios = s_in * s_w / gd_scale
    pairs = [_mult_shift(float(r)) for r in gd_ratios]
    mult = np.asarray([p[0] for p in pairs], dtype=np.int32)
    shift = np.asarray([p[1] for p in pairs], dtype=np.int32)
    layers.append(
        _make_layer(
            op=OP_DWCONV2D,
            in_c=out_c,
            out_c=out_c,
            k=encode_kernel(gd.kh, gd.kw),
            stride=1,
            pad=0,
            activation=ACT_NONE,
            in_zp=in_zp,
            out_zp=0,
            weights=weights,
            bias=bias,
            mult=mult,
            shift=shift,
        )
    )
    s_in = gd_scale
    in_zp = 0

    # ---- optional 1x1 ReLU6 neck (standard CONV2D) ----------------------
    neck_scale = 0.0
    if model.neck is not None:
        neck = model.neck
        if (
            neck.kh != 1
            or neck.kw != 1
            or neck.stride != 1
            or neck.pad != 0
            or neck.groups != 1
            or neck.in_c != out_c
            or neck.out_c != out_c
        ):
            raise ExportError("neck must be a 1x1 stride-1 pad-0 standard conv")
        neck_scale = max(float(neck_max), 0.0) / 127.0
        neck_scale = max(neck_scale, MIN_ACTIVATION_SCALE)
        weights, s_w = _quantise_weight_channelwise(neck.conv.weight, False)
        bias = _int32_bias(neck.conv.bias, s_in, s_w)
        ratios = s_in * s_w / neck_scale
        pairs = [_mult_shift(float(r)) for r in ratios]
        mult = np.asarray([p[0] for p in pairs], dtype=np.int32)
        shift = np.asarray([p[1] for p in pairs], dtype=np.int32)
        layers.append(
            _make_layer(
                op=OP_CONV2D,
                in_c=out_c,
                out_c=out_c,
                k=encode_kernel(1, 1),
                stride=1,
                pad=0,
                activation=ACT_RELU6_Q,
                in_zp=in_zp,
                out_zp=0,
                weights=weights,
                bias=bias,
                mult=mult,
                shift=shift,
            )
        )
        s_in = neck_scale
        in_zp = 0

    # ---- final linear head(s) -------------------------------------------
    if model.head2 is not None:
        head_w = torch.cat(
            [model.head1.weight.detach(), model.head2.weight.detach()], dim=0
        )
        head_b = torch.cat(
            [model.head1.bias.detach(), model.head2.bias.detach()], dim=0
        )
    else:
        head_w = model.head1.weight.detach()
        head_b = model.head1.bias.detach()
    if int(head_w.shape[0]) != spec.out_dim or int(head_w.shape[1]) != out_c:
        raise ExportError(
            f"head shape {tuple(head_w.shape)} does not match out_dim {spec.out_dim}"
        )
    w_np = head_w.cpu().numpy().astype(np.float64)
    max_abs = np.max(np.abs(w_np), axis=1)
    s_w = np.maximum(max_abs / 127.0, 1.0e-8)
    wq = np.clip(
        _round_half_away(w_np / s_w[:, None]), -127.0, 127.0
    ).astype(np.int8)
    wq = wq.reshape(spec.out_dim, 1, 1, out_c)
    bias = _int32_bias(head_b, s_in, s_w)
    ratios = s_in * s_w * Q12_SCALE
    pairs = [_mult_shift(float(r)) for r in ratios]
    mult = np.asarray([p[0] for p in pairs], dtype=np.int32)
    shift = np.asarray([p[1] for p in pairs], dtype=np.int32)
    layers.append(
        _make_layer(
            op=OP_LINEAR,
            in_c=out_c,
            out_c=spec.out_dim,
            k=1,
            stride=1,
            pad=0,
            activation=ACT_NONE,
            in_zp=in_zp,
            out_zp=0,
            weights=wq,
            bias=bias,
            mult=mult,
            shift=shift,
            flags=LAYER_FLAG_OUT_Q12,
        )
    )

    info = {
        "channel_scales": [float(x) for x in channel_scales],
        "gdconv_scale": float(gd_scale),
        "gdconv_hw": [int(gd.kh), int(gd.kw)],
        "gdconv_activation": "NONE",
        "gdconv_in_c": int(out_c),
        "neck": (
            {
                "scale": float(neck_scale),
                "channels": int(out_c),
                "k": 1,
                "activation": "RELU6_Q",
            }
            if model.neck is not None
            else None
        ),
    }
    return layers, info


def macs_from_layers(spec: ModelSpec, layers: Sequence[Z8AILayer]) -> int:
    h, w, c = spec.in_h, spec.in_w, spec.in_c
    macs = 0
    for layer in layers:
        if layer.op in (OP_CONV2D, OP_DWCONV2D):
            kh, kw = decode_kernel(layer.k)
            oh = (h + 2 * layer.pad - kh) // layer.stride + 1
            ow = (w + 2 * layer.pad - kw) // layer.stride + 1
            macs += (
                oh
                * ow
                * layer.out_c
                * (c if layer.op == OP_CONV2D else 1)
                * kh
                * kw
            )
            h, w, c = oh, ow, layer.out_c
        elif layer.op == OP_GAP:
            h, w = 1, 1
        elif layer.op == OP_LINEAR:
            macs += layer.in_c * layer.out_c
            h, w, c = 1, 1, layer.out_c
    return int(macs)


# ---------------------------------------------------------------------------
# Public export API
# ---------------------------------------------------------------------------


def export_model(
    model: Z8Backbone,
    spec: ModelSpec,
    calibration_batches: Sequence[torch.Tensor],
    output_path: str | pathlib.Path,
    *,
    source: str = "",
    verify_samples: int = 8,
    verbose: bool = True,
) -> dict:
    """Fold BN, quantise, pack, self-check, and write ``.z8ai`` + JSON."""
    output_path = pathlib.Path(output_path)
    if not calibration_batches:
        raise ExportError("calibration_batches must not be empty")
    device = next(model.parameters()).device

    model.eval()
    model.set_qat(False)
    model.fold_bn()

    maxima, gdconv_max, neck_max, gdconv_hw = calibrate(
        model, calibration_batches, device
    )
    layers, quant_info = build_layers(
        model, spec, maxima, gdconv_max, gdconv_hw, neck_max
    )
    blob = pack_z8ai(
        model_kind=spec.kind,
        in_w=spec.in_w,
        in_h=spec.in_h,
        in_c=spec.in_c,
        layers=layers,
        out_dim=spec.out_dim,
        head1_dim=spec.head1_dim,
        head2_dim=spec.head2_dim,
        in_scale_q16=INPUT_SCALE_Q16,
        in_zp=INPUT_ZP,
        out_scale_q16=int(Q12_SCALE),
        out_zp=0,
    )
    parsed = unpack_z8ai(blob)

    if len(parsed.layers) < 2:
        raise ExportError("model must end with GDConv + LINEAR")
    final_layer = parsed.layers[-1]
    neck_layer: Z8AILayer | None = None
    if model.neck is not None:
        if len(parsed.layers) < 3:
            raise ExportError("neck model must end with GDConv + neck + LINEAR")
        neck_layer = parsed.layers[-2]
        gd_layer = parsed.layers[-3]
        if (
            neck_layer.op != OP_CONV2D
            or neck_layer.k != encode_kernel(1, 1)
            or neck_layer.stride != 1
            or neck_layer.pad != 0
            or neck_layer.activation != ACT_RELU6_Q
            or (neck_layer.in_c, neck_layer.out_c) != (model.channels, model.channels)
            or neck_layer.weight_bytes != model.channels * model.channels
        ):
            raise ExportError("penultimate neck is not the expected 1x1 ReLU6 CONV2D")
    else:
        gd_layer = parsed.layers[-2]
    if (
        gd_layer.op != OP_DWCONV2D
        or gd_layer.activation != ACT_NONE
        or gd_layer.stride != 1
        or gd_layer.pad != 0
        or (gd_layer.in_c, gd_layer.out_c) != (model.channels, model.channels)
    ):
        raise ExportError(
            "layer before LINEAR/neck is not the expected ACT_NONE depthwise GDConv"
        )
    if (gd_layer.kh, gd_layer.kw) != (model.gdconv.kh, model.gdconv.kw):
        raise ExportError(
            f"exported GDConv kernel {gd_layer.kh}x{gd_layer.kw} != "
            f"model {model.gdconv.kh}x{model.gdconv.kw}"
        )
    if gd_layer.weight_bytes != model.channels * gd_layer.kh * gd_layer.kw:
        raise ExportError("GDConv weight byte count mismatch")
    if final_layer.op != OP_LINEAR or not final_layer.out_q12:
        raise ExportError("final layer must be Q12 LINEAR")
    if any(layer.op == OP_GAP for layer in parsed.layers):
        raise ExportError("GDConv export must not contain OP_GAP")

    macs = macs_from_layers(spec, parsed.layers)
    analytic_macs = count_macs(model, spec.in_w, spec.in_h)
    if macs != analytic_macs:
        raise ExportError(
            f"layer MACs {macs} != analytic MACs {analytic_macs}"
        )
    if not (spec.mac_min <= macs <= spec.mac_max):
        raise ExportError(
            f"{spec.name} MACs {macs} outside budget "
            f"[{spec.mac_min:.0f}, {spec.mac_max:.0f}]"
        )
    if len(blob) > spec.size_max_bytes:
        raise ExportError(
            f"{spec.name} size {len(blob)} exceeds {spec.size_max_bytes}"
        )

    # ---- integer reference vs folded FP32 on calibration samples --------
    limit = max(1, int(verify_samples))
    diffs: list[np.ndarray] = []
    samples = 0
    for batch in calibration_batches:
        xb = _as_tensor_input(batch)
        for index in range(int(xb.shape[0])):
            if samples >= limit:
                break
            xs = xb[index : index + 1].to(device)
            with torch.no_grad():
                fp = model(xs).detach().cpu().numpy().astype(np.float64)[0]
            rgb = np.clip(
                np.rint(xb[index].permute(1, 2, 0).numpy() * 255.0), 0, 255
            ).astype(np.uint8)
            integer_float = (
                infer_z8ai_ref(blob, rgb).output.astype(np.float64) / Q12_SCALE
            )
            diffs.append(np.abs(integer_float - fp).reshape(-1))
            samples += 1
        if samples >= limit:
            break

    if not diffs:
        raise ExportError("no calibration samples available for FP32/INT8 check")
    all_diffs = np.concatenate(diffs)
    max_abs = float(np.max(all_diffs))
    mean_abs = float(np.mean(all_diffs))
    if not math.isfinite(max_abs):
        raise ExportError("integer reference produced non-finite error")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(blob)
    digest = hashlib.sha256(blob).hexdigest()

    report = {
        "model": spec.name,
        "kind": spec.kind,
        "source": source,
        "file": str(output_path),
        "bytes": len(blob),
        "sha256": digest,
        "size_max_bytes": spec.size_max_bytes,
        "macs": macs,
        "macs_m": macs / 1.0e6,
        "mac_range": [spec.mac_min, spec.mac_max],
        "params": count_params(model),
        "in_w": spec.in_w,
        "in_h": spec.in_h,
        "in_c": spec.in_c,
        "out_dim": spec.out_dim,
        "head1_dim": spec.head1_dim,
        "head2_dim": spec.head2_dim,
        "num_layers": len(parsed.layers),
        "scratch_bytes": parsed.header.scratch_bytes,
        "payload_bytes": parsed.header.payload_bytes,
        "payload_crc32": f"{parsed.header.payload_crc32:08x}",
        "header_crc32": f"{parsed.header.header_crc32:08x}",
        "fp32_int8": {
            "max_abs": max_abs,
            "mean_abs": mean_abs,
            "samples": samples,
            "q12_scale": Q12_SCALE,
        },
        "gdconv": {
            "op": gd_layer.op_name,
            "kh": gd_layer.kh,
            "kw": gd_layer.kw,
            "k_encoded": gd_layer.k,
            "pad": gd_layer.pad,
            "stride": gd_layer.stride,
            "activation": "NONE",
            "channels": gd_layer.out_c,
            "weight_bytes": gd_layer.weight_bytes,
        },
        "neck": (
            {
                "op": neck_layer.op_name,
                "k": neck_layer.k,
                "stride": neck_layer.stride,
                "pad": neck_layer.pad,
                "activation": "RELU6_Q",
                "channels": neck_layer.out_c,
                "weight_bytes": neck_layer.weight_bytes,
            }
            if neck_layer is not None
            else None
        ),
        "quant": quant_info,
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
                "weight_bytes": layer.weight_bytes,
            }
            for layer in parsed.layers
        ],
    }
    json_path = output_path.with_suffix(".json")
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if verbose:
        print(
            f"[export] {spec.name}: {len(blob)} bytes, {macs / 1e6:.4f} MMACs, "
            f"{len(parsed.layers)} layers, scratch {parsed.header.scratch_bytes} B, "
            f"GDConv {gd_layer.kh}x{gd_layer.kw} k=0x{gd_layer.k:04x} ACT_NONE"
        )
        print(
            f"[export] CRC32 header=0x{parsed.header.header_crc32:08x} "
            f"payload=0x{parsed.header.payload_crc32:08x}"
        )
        print(
            f"[export] integer vs FP32: max_abs={max_abs:.6f} "
            f"mean_abs={mean_abs:.6f} over {len(diffs)} sample(s)"
        )
        print(f"[export] wrote {output_path} and {json_path}")
    return report


# ---------------------------------------------------------------------------
# Checkpoint CLI
# ---------------------------------------------------------------------------


def _load_checkpoint(path: pathlib.Path, name: str) -> tuple[Z8Backbone, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    folded = bool(payload.get("bn_folded", False)) if isinstance(payload, dict) else False
    state = payload.get("model_state", payload) if isinstance(payload, dict) else payload
    model = build_model(name)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if folded:
        bad_missing = [key for key in missing if ".bn." not in key]
    else:
        bad_missing = list(missing)
    if unexpected or bad_missing:
        raise ExportError(
            f"checkpoint mismatch: missing={bad_missing} unexpected={unexpected}"
        )
    if folded:
        import torch.nn as nn

        for block in model.blocks:
            block.bn = nn.Identity()
        # The GDConv BN was folded in the same pass; its state_dict keys are
        # intentionally absent from a folded checkpoint.
        model.gdconv.bn = nn.Identity()
    model.eval()
    return model, payload


def _load_calibration(path: pathlib.Path, spec: ModelSpec) -> list[torch.Tensor]:
    data = np.load(path)
    if hasattr(data, "files"):
        if "images" in data.files:
            arr = data["images"]
        elif "arr_0" in data.files:
            arr = data["arr_0"]
        else:
            raise ExportError(f"no images/arr_0 array in {path}")
    else:
        arr = data
    arr = np.asarray(arr)
    if arr.ndim != 4 or arr.shape[1:] != (spec.in_h, spec.in_w, 3):
        raise ExportError(
            f"calibration array must be (N,{spec.in_h},{spec.in_w},3), "
            f"got {arr.shape}"
        )
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
    return [tensor[i : i + 4] for i in range(0, tensor.shape[0], 4)]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(MODEL_SPECS))
    parser.add_argument("--checkpoint", required=True, type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--calib-npz", type=pathlib.Path, default=None)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)

    spec = MODEL_SPECS[args.model]
    model, payload = _load_checkpoint(args.checkpoint, args.model)
    if args.calib_npz is not None:
        batches = _load_calibration(args.calib_npz, spec)
    else:
        print(
            "[export] warning: no --calib-npz supplied; using random calibration "
            "data (fine for smoke tests, not for production accuracy)",
            file=sys.stderr,
        )
        generator = torch.Generator().manual_seed(args.seed)
        batches = [
            torch.rand(args.samples, 3, spec.in_h, spec.in_w, generator=generator)
        ]
    report = export_model(
        model,
        spec,
        batches,
        args.output,
        source=str(args.checkpoint),
    )
    print(json.dumps({k: report[k] for k in ("bytes", "macs_m", "fp32_int8")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
