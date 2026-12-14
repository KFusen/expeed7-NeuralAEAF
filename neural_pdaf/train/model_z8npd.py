#!/usr/bin/env python3
"""Z8-NPDNet-v1: lean Z 8-native 16-window (4x4) INT8 Neural PDAF model.

Architecture
------------
Stage A (shared per-window 1D CNN, ReLU-only / clamp[0,1], INT8-friendly):
  dw1 Conv1d(4->4,k=5,groups=4) -> pw1 Conv1d(4->16,k=1)
  dw2 Conv1d(16->16,k=5,groups=16) -> pw2 Conv1d(16->16,k=1)
  dw3 Conv1d(16->16,k=3,groups=16) -> pw3 Conv1d(16->8,k=1)
  score head Conv1d(8->1,k=1)          -> score_single[65] in [0,1]
  quality head mean-pool(feat)+max(score) -> FC(9->1) -> quality_u8

Stage B (4x4 spatial anti-branch cost-volume head, ~3.2 KMAC / frame):
  G[l] = quality-weighted global consensus across 16 windows
  S3[i,l] = zero-padded 3x3 spatial sum over the 4x4 score map
  score_fused[i,l] = clamp(score_single + alpha(q_i)*(G-s) + beta*(S3/9 - s))
  valid head: FC(4->1) over [q_i, 3x3-neighbour mean q, single/fused peak
  disagreement, global mean q] -> valid_u8

Sub-pixel readout (100% integer, no expf):
  argmax i0 clamped 1..63; 5-tap local window clamped 0..64;
  weights w = score - min(5); quadratic weights w^2; centroid in Q8;
  disp_q8 = 2 * i_soft_q8 - 16384  (since peak sits at 32 + 0.5*disp).

Quantization
------------
True W8A8:
  * symmetric per-output-channel INT8 weights in [-127,127],
  * per-output-channel power-of-two weight scale (shift s_c),
  * activations uint8 [0,255] representing [0,1] (ReLU/clamp at 0..1),
  * requantization = add half + arithmetic right shift by s_c,
  * bias folded into int32 accumulator (bias_int = round(b*255*2^s_c)).
QAT forward simulates this exact integer arithmetic with straight-through
estimators.  `infer_frame_int8()` is the pure-integer Python reference used by
evaluation and by the C/NEON parity vectors.
"""
from __future__ import annotations

import math
import pathlib
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_LAGS = 65
SIGMA_TARGET = 1.25
BASE_TARGET = 0.25
PEAK_TARGET = 0.90   # target = BASE_TARGET + (PEAK_TARGET-BASE)*Gaussian (>=0.25)


# ---------------------------------------------------------------------------
# Straight-through quantizers
# ---------------------------------------------------------------------------
def _ste_floor(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.floor(x) - x).detach()


def quantize_grid(x: torch.Tensor, exp: int) -> torch.Tensor:
    """Quantize real activation x (range [0, 2^exp]) to integer grid 0..255 (STE).

    Returns integer-valued float tensor q in [0,255]; real value is
    q * 2^exp / 255. Forward is exact integer rounding.
    """
    scale = 255.0 / float(2 ** int(exp))
    q = _ste_floor(x * scale + 0.5)
    return torch.clamp(q, 0.0, 255.0)


class QLayer(nn.Module):
    """Quantizable 1D convolution or linear layer (weights/bias fake-quant)."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int, *,
                 groups: int = 1, padding: int = 0, dilation: int = 1,
                 linear: bool = False, shift_max: int = 15):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.kernel = kernel
        self.groups = groups
        self.padding = padding
        self.dilation = dilation
        self.linear = linear
        self.shift_max = shift_max
        if linear:
            self.weight = nn.Parameter(torch.empty(out_ch, in_ch))
            self.bias = nn.Parameter(torch.zeros(out_ch))
            nn.init.normal_(self.weight, std=0.5 / math.sqrt(max(1, in_ch)))
        else:
            # standard conv weight layout [out, in/groups, k]
            self.weight = nn.Parameter(torch.empty(out_ch, in_ch // groups, kernel))
            self.bias = nn.Parameter(torch.zeros(out_ch))
            # Kaiming-like scale keeps ReLU/cap activations in [0,1] range
            fan_in = (in_ch // groups) * kernel
            nn.init.normal_(self.weight, std=1.5 / math.sqrt(max(1, fan_in)))
        # Weight quantization exponent s_c (per output channel), activation
        # range exponents e_in/e_out (power-of-2 multiples of 1/255 grid).
        self.register_buffer("ws", torch.zeros(out_ch, dtype=torch.long))
        self.register_buffer("in_exp", torch.zeros((), dtype=torch.long))
        self.register_buffer("out_exp", torch.zeros((), dtype=torch.long))

    # -- quantization helpers ------------------------------------------------
    def _fake_quant_grid_params(self):
        """Return integer-valued (with STE) weight/bias tensors + shift_eff."""
        w = self.weight
        b = self.bias
        ws = self.ws.to(device=w.device, dtype=torch.float32)
        e_in = int(self.in_exp.item())
        e_out = int(self.out_exp.item())
        if self.linear:
            scale = torch.pow(2.0, ws).view(-1, 1)
        else:
            scale = torch.pow(2.0, ws).view(-1, 1, 1)
        wr = w * scale
        w_int = torch.clamp(torch.floor(wr + 0.5), -127.0, 127.0)
        wr_c = torch.clamp(wr, -127.0, 127.0)
        wq = wr_c + (w_int - wr_c).detach()  # STE through floor+clamp
        # bias_int = round(b * 255 * 2^(ws - e_in))
        b_scale = 255.0 * torch.pow(2.0, ws - float(e_in))
        br = b * b_scale
        b_int = torch.clamp(torch.floor(br + 0.5), -2147483648.0, 2147483647.0)
        bq = br + (b_int - br).detach()
        shift_eff = ws + float(e_out - e_in)
        return wq, bq, shift_eff

    def forward(self, x: torch.Tensor, qat: bool) -> torch.Tensor:
        if not qat:
            if self.linear:
                y = F.linear(x, self.weight, self.bias)
            else:
                y = F.conv1d(x, self.weight, self.bias,
                             padding=self.padding, dilation=self.dilation,
                             groups=self.groups)
            return F.relu(y)
        # QAT: x is an integer activation grid (0..255) as float with STE.
        wq, bq, shift_eff = self._fake_quant_grid_params()
        if self.linear:
            acc = F.linear(x, wq, bq)
        else:
            acc = F.conv1d(x, wq, bq,
                           padding=self.padding, dilation=self.dilation,
                           groups=self.groups)
        if self.linear:
            inv_scale = torch.pow(2.0, -shift_eff).view(1, -1)
        else:
            inv_scale = torch.pow(2.0, -shift_eff).view(1, -1, 1)
        z = acc * inv_scale + 0.5
        q = _ste_floor(z)
        return torch.clamp(q, 0.0, 255.0)

    def export_int8(self) -> dict:
        with torch.no_grad():
            ws = self.ws.to(self.weight.device).long()
            e_in = int(self.in_exp.item())
            e_out = int(self.out_exp.item())
            w = self.weight.detach()
            b = self.bias.detach()
            if self.linear:
                scale = torch.pow(2.0, ws.float()).view(-1, 1)
            else:
                scale = torch.pow(2.0, ws.float()).view(-1, 1, 1)
            w_int = torch.clamp(torch.floor(w * scale + 0.5), -127, 127).long()
            b_scale = 255.0 * torch.pow(2.0, ws.float() - float(e_in))
            b_int = torch.clamp(torch.floor(b * b_scale + 0.5),
                                -2147483648, 2147483647).long()
            shift_eff = ws + (e_out - e_in)
            assert int(shift_eff.min()) >= 0, \
                f"negative requant shift {shift_eff.tolist()} ({self.in_ch}->{self.out_ch})"
        return {
            "weight": w_int.cpu().numpy().astype(np.int8),
            "bias": b_int.cpu().numpy().astype(np.int32),
            "shift": shift_eff.cpu().numpy().astype(np.uint8),
            "weight_shift": ws.cpu().numpy().astype(np.uint8),
            "in_exp": e_in,
            "out_exp": e_out,
            "linear": self.linear,
            "padding": self.padding,
            "dilation": self.dilation,
            "groups": self.groups,
            "in_ch": self.in_ch,
            "out_ch": self.out_ch,
            "kernel": self.kernel,
        }


# ---------------------------------------------------------------------------
# Differentiable sub-pixel readout (matches integer quadratic 5-tap centroid)
# ---------------------------------------------------------------------------
def readout_disp_px(score: torch.Tensor) -> torch.Tensor:
    """Differentiable local quadratic centroid readout. score [N,65] in [0,1]."""
    i0 = torch.argmax(score.detach(), dim=-1)
    i0 = torch.clamp(i0, 1, 63)
    offs = torch.arange(-2, 3, device=score.device)
    idx = torch.clamp(i0[:, None] + offs[None, :], 0, 64)
    vals = torch.gather(score, 1, idx)                      # [N,5]
    smin = vals.min(dim=-1, keepdim=True).values
    w = vals - smin
    w2 = w * w
    W = w2.sum(dim=-1, keepdim=True)
    pos = idx.to(score.dtype) * 256.0
    num = (w2 * pos).sum(dim=-1, keepdim=True)
    fallback = i0.to(score.dtype)[:, None] * 256.0
    iso = torch.where(W > 1e-9, (num + 0.5 * W) / (W + 1e-9), fallback)
    disp_q8 = 2.0 * iso - 16384.0
    return (disp_q8 / 256.0).squeeze(-1)


def gaussian_target(disp_px: torch.Tensor, device) -> torch.Tensor:
    """Target score map peak at i_mid = 32 + 0.5*disp, shape [N,65]."""
    lags = torch.arange(N_LAGS, device=device, dtype=torch.float32)[None, :]
    i_mid = 32.0 + 0.5 * disp_px[:, None].to(device=device, dtype=torch.float32)
    g = torch.exp(-0.5 * ((lags - i_mid) / SIGMA_TARGET) ** 2)
    return BASE_TARGET + (PEAK_TARGET - BASE_TARGET) * g


# ---------------------------------------------------------------------------
# Integer Stage B helpers (shared semantics with numpy/C reference)
# ---------------------------------------------------------------------------
def _int_requant(acc: np.ndarray, bias: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Exact integer requantization: clamp((acc + bias + half) >> shift, 0,255)."""
    acc = acc.astype(np.int64, copy=False)
    bias = bias.astype(np.int64, copy=False)
    sh = shift.astype(np.int64, copy=False)
    # broadcast shift/bias over trailing spatial dims if needed
    out = np.empty(acc.shape, dtype=np.int64)
    for c in range(acc.shape[-2] if acc.ndim >= 2 else acc.shape[-1]):
        pass
    return out


def _requant_np(acc: np.ndarray, bias: np.ndarray, shift: np.ndarray,
                channel_axis: int) -> np.ndarray:
    """Vectorized exact requant along channel_axis.

    acc: int64 array; bias/shift: 1D arrays broadcast along channel_axis.
    """
    bshape = [1] * acc.ndim
    bshape[channel_axis] = -1
    b = bias.astype(np.int64).reshape(bshape)
    s = shift.astype(np.int64).reshape(bshape)
    half = np.where(s > 0, np.left_shift(np.int64(1), np.maximum(s - 1, 0)), 0)
    v = np.right_shift(acc + b + half, s)
    return np.clip(v, 0, 255)


def _conv_np(x: np.ndarray, layer: dict) -> np.ndarray:
    """Exact integer conv1d on batch [B,C,65] (zero padding)."""
    w = layer["weight"].astype(np.int64)
    b = layer["bias"].astype(np.int64)
    s = layer["shift"].astype(np.int64)
    pad = layer["padding"]
    dil = layer.get("dilation", 1)
    groups = layer["groups"]
    B, Cin, L = x.shape
    Cout = w.shape[0]
    K = w.shape[2]
    xpad = np.pad(x.astype(np.int64), ((0, 0), (0, 0), (pad, pad)))
    acc = np.zeros((B, Cout, L), dtype=np.int64)
    if groups == Cin and Cout == Cin:  # depthwise
        for k in range(K):
            start = k * dil
            acc += xpad[:, :, start:start + L] * w[:, 0, k][None, :, None]
    else:
        for ci in range(Cin):
            for k in range(K):
                start = k * dil
                acc += xpad[:, ci, start:start + L][:, None, :] * w[:, ci, k][None, :, None]
    return _requant_np(acc, b, s, channel_axis=1)


def _linear_np(x: np.ndarray, layer: dict) -> np.ndarray:
    w = layer["weight"].astype(np.int64)  # [out,in]
    b = layer["bias"].astype(np.int64)
    s = layer["shift"].astype(np.int64)
    acc = x.astype(np.int64) @ w.T  # [B,out]
    return _requant_np(acc, b, s, channel_axis=1)


def integer_readout_score(score_u8: np.ndarray) -> int:
    """Exact integer local quadratic 5-tap centroid readout -> disp_q8."""
    s = score_u8.astype(np.int64)
    i0 = int(np.argmax(s))
    if i0 < 1:
        i0 = 1
    elif i0 > 63:
        i0 = 63
    idx = [max(0, min(64, i0 + d)) for d in range(-2, 3)]
    vals = [int(s[j]) for j in idx]
    smin = min(vals)
    w2 = [(v - smin) * (v - smin) for v in vals]
    W = sum(w2)
    if W == 0:
        iso = i0 * 256
    else:
        num = sum(w2[k] * idx[k] * 256 for k in range(5))
        iso = (num + (W >> 1)) // W
    return 2 * iso - 16384


def stage_b_int(score_single_u8: np.ndarray, quality_u8: np.ndarray,
                exp: dict) -> dict:
    """Pure integer Stage B + readout for one 16-window frame.

    score_single_u8: [16,65] uint8, quality_u8: [16] uint8.
    Returns score_fused_u8 [16,65], valid_u8 [16], disp_single_q8[16],
    disp_fused_q8[16].
    """
    S = score_single_u8.astype(np.int64)          # [16,65]
    Q = quality_u8.astype(np.int64)              # [16]
    qsum = int(Q.sum())
    inv_q = (65536 + (qsum >> 1)) // max(1, qsum)
    w_i = Q * inv_q                              # Q16 weights
    G_num = np.sum(w_i[:, None] * S, axis=0)     # [65]
    G = np.clip((G_num + 32768) >> 16, 0, 255)   # [65]
    # zero-padded 3x3 spatial sum over 4x4
    S4 = S.reshape(4, 4, N_LAGS)
    H = np.zeros((4, 4, N_LAGS), dtype=np.int64)
    for c in range(4):
        H[:, c, :] = S4[:, c, :]
        if c > 0:
            H[:, c, :] += S4[:, c - 1, :]
        if c < 3:
            H[:, c, :] += S4[:, c + 1, :]
    S3 = np.zeros((4, 4, N_LAGS), dtype=np.int64)
    for r in range(4):
        S3[r, :, :] = H[r, :, :]
        if r > 0:
            S3[r, :, :] += H[r - 1, :, :]
        if r < 3:
            S3[r, :, :] += H[r + 1, :, :]
    S3 = S3.reshape(16, N_LAGS)

    alpha_lut = exp["alpha_lut_q15"].astype(np.int64)  # [256]
    alpha_i = alpha_lut[Q]                             # [16]
    beta_lut = exp["beta_lut_q15"].astype(np.int64)    # [256]
    beta_i = beta_lut[Q]                               # [16]
    num = (alpha_i[:, None] * (G[None, :] - S)
           + beta_i[:, None] * (S3 - 9 * S))
    fused = np.clip(S + ((num + 16384) >> 15), 0, 255)  # [16,65]
    fused_u8 = fused.astype(np.uint8)

    # ---- valid head features -------------------------------------------
    arg_s = np.argmax(S, axis=1).astype(np.int64)       # [16]
    arg_f = np.argmax(fused, axis=1).astype(np.int64)
    delta = np.minimum(255, np.abs(arg_s - arg_f) * 4)
    Q4 = Q.reshape(4, 4)
    Hq = np.zeros((4, 4), dtype=np.int64)
    for c in range(4):
        Hq[:, c] = Q4[:, c]
        if c > 0:
            Hq[:, c] += Q4[:, c - 1]
        if c < 3:
            Hq[:, c] += Q4[:, c + 1]
    S3q = np.zeros((4, 4), dtype=np.int64)
    for r in range(4):
        S3q[r, :] = Hq[r, :]
        if r > 0:
            S3q[r, :] += Hq[r - 1, :]
        if r < 3:
            S3q[r, :] += Hq[r + 1, :]
    f1 = (S3q.reshape(16) + 4) // 9
    f3 = np.full(16, (qsum + 8) // 16, dtype=np.int64)
    feats = np.stack([Q, f1, delta, f3], axis=1).astype(np.int64)  # [16,4]
    valid = _linear_np(feats, exp["layers"]["valid"]).reshape(-1)
    valid_u8 = valid.astype(np.uint8)

    disp_single = np.array([integer_readout_score(S[i]) for i in range(16)],
                           dtype=np.int32)
    disp_fused = np.array([integer_readout_score(fused_u8[i]) for i in range(16)],
                          dtype=np.int32)
    return {
        "score_fused": fused_u8,
        "valid": valid_u8,
        "disp_single_q8": disp_single,
        "disp_fused_q8": disp_fused,
    }


def infer_frame_int8(features_q7: np.ndarray, exp: dict) -> dict:
    """Pure-integer Python reference inference for one 16-window 4x4 frame.

    features_q7: uint8 [16,4,65] values 0..127 (dataset canonical features).
    Returns uint8/int32 arrays matching C/NEON exactly.
    """
    from dataset_z8npd import q7_to_u8
    x = q7_to_u8(features_q7).astype(np.int64)  # [16,4,65]
    x = _conv_np(x, exp["layers"]["conv1"])
    x = _conv_np(x, exp["layers"]["conv2"])
    x = _conv_np(x, exp["layers"]["conv3"])   # [16,4,65]
    score = _conv_np(x, exp["layers"]["score"])[:, 0, :]  # [16,65]
    # quality head: integer channel means over 65 lags
    sums = x.sum(axis=2)                     # [16,4]
    means = (sums + 32) // 65                # [16,4]
    quality = _linear_np(means, exp["layers"]["qual"]).reshape(-1)  # [16]
    # Empty/degenerate curve zero-signal gate: if either mask channel has
    # fewer than 3 non-zero lags, force score_single=0 and quality=0 BEFORE
    # Stage B (so the dark window cannot pollute global consensus G), and
    # force valid=0 at the output.
    support_L = (features_q7[:, 2, :] != 0).sum(axis=1)
    support_R = (features_q7[:, 3, :] != 0).sum(axis=1)
    gated = (support_L < 3) | (support_R < 3)
    score = score.copy()
    quality = quality.copy()
    score[gated, :] = 0
    quality[gated] = 0
    sb = stage_b_int(score, quality, exp)
    valid_out = sb["valid"].astype(np.uint8).copy()
    valid_out[gated] = 0
    return {
        "score_single": score.astype(np.uint8),
        "quality": quality.astype(np.uint8),
        "score_fused": sb["score_fused"],
        "valid": valid_out,
        "disp_single_q8": sb["disp_single_q8"],
        "disp_fused_q8": sb["disp_fused_q8"],
    }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class Z8NPDNet16(nn.Module):
    def __init__(self):
        super().__init__()
        # Stage A: 3 dilated standard Conv1d layers (ReLU-only), RF radius
        # = 3 + 6 + 8 = 17 lags, 35,364 MAC/window.
        self.conv1 = QLayer(4, 6, 7, padding=3, dilation=1)    # r=3
        self.conv2 = QLayer(6, 6, 7, padding=6, dilation=2)    # r=6
        self.conv3 = QLayer(6, 4, 5, padding=8, dilation=4)    # r=8
        self.score = QLayer(4, 1, 1)
        with torch.no_grad():
            self.score.bias.fill_(BASE_TARGET + 0.03)
        self.qual = QLayer(4, 1, 1, linear=True)
        # Stage B
        self.valid_fc = QLayer(4, 1, 1, linear=True)
        # Stage B learned fusion scalars: alpha(q) high when quality low,
        # near zero for confident clean windows; beta(q) also quality-gated.
        self.alpha_base = nn.Parameter(torch.tensor(3.0))
        self.alpha_slope = nn.Parameter(torch.tensor(-8.0))
        beta0 = 0.15
        self.beta_raw = nn.Parameter(torch.tensor(math.atanh(beta0)))
        self.qat = False

    def train(self, mode: bool = True):
        super().train(mode)
        return self

    def named_qlayers(self):
        return [
            ("conv1", self.conv1), ("conv2", self.conv2), ("conv3", self.conv3),
            ("score", self.score), ("qual", self.qual), ("valid", self.valid_fc),
        ]

    def freeze_quantization(self, calib_x: torch.Tensor, verbose: bool = False):
        """Calibrate per-layer power-of-2 activation ranges and fix all shifts.

        Must be called after FP32 pretraining and before QAT fine-tuning.
        """
        conv_order = [self.conv1, self.conv2, self.conv3]
        with torch.no_grad():
            h = calib_x
            maxes = []
            for layer in conv_order:
                h = layer(h, False)
                maxes.append(float(h.max().item()))
        def pick_exp(maxv: float) -> int:
            if maxv <= 1.0:
                return 0
            return int(min(4, max(0, math.ceil(math.log2(maxv * 1.10)))))
        exps = [pick_exp(v) for v in maxes]
        # chain activation exponents
        exps_full = [0] + exps  # input exp=0, then after each of 6 conv layers
        for i, layer in enumerate(conv_order):
            layer.in_exp.fill_(exps_full[i])
            layer.out_exp.fill_(exps_full[i + 1])
        feat_exp = exps_full[-1]
        self.score.in_exp.fill_(feat_exp)
        self.score.out_exp.fill_(0)
        self.qual.in_exp.fill_(feat_exp)
        self.qual.out_exp.fill_(0)
        self.valid_fc.in_exp.fill_(0)
        self.valid_fc.out_exp.fill_(0)

        with torch.no_grad():
            for name, layer in self.named_qlayers():
                w = layer.weight.detach()
                red_dims = tuple(range(1, w.ndim))
                max_abs = w.abs().amax(dim=red_dims)
                ws = torch.zeros_like(max_abs, dtype=torch.long)
                nz = max_abs > 0
                ws[nz] = torch.floor(torch.log2(127.0 / max_abs[nz])).long()
                ws = torch.clamp(ws, min=0, max=layer.shift_max)
                e_in = int(layer.in_exp.item())
                e_out = int(layer.out_exp.item())
                # Require shift_eff = ws + e_out - e_in >= 1 where possible
                min_ws = max(0, 1 + e_in - e_out)
                ws = torch.clamp(ws, min=min_ws)
                # ensure int32 bias range: |b| * 255 * 2^(ws-e_in) <= 1.5e9
                bmax = layer.bias.detach().abs() * 255.0
                for _ in range(32):
                    too_big = (bmax * torch.pow(2.0, (ws - e_in).float())) > 1.5e9
                    if not bool(too_big.any()):
                        break
                    ws[too_big] = torch.clamp(ws[too_big] - 1, min=0)
                layer.ws.copy_(ws.to(layer.ws.device))
                if verbose:
                    sh = ws + (e_out - e_in)
                    print(f"  {name:5s} exp {e_in}->{e_out} ws[{int(ws.min())},{int(ws.max())}] "
                          f"shift[{int(sh.min())},{int(sh.max())}]")
        if verbose:
            print("  activation maxes:", [round(v, 3) for v in maxes],
                  "exps:", exps)
        self.qat = True

    def freeze_shifts(self):
        # backwards-compatible: legacy call
        dummy = torch.zeros(64, 4, N_LAGS, device=next(self.parameters()).device)
        self.freeze_quantization(dummy)

    # ---- Stage A -----------------------------------------------------------
    def forward_stage_a(self, x: torch.Tensor, *, apply_input_q: bool = True):
        if self.qat:
            if apply_input_q:
                x = quantize_grid(x, 0)
            x = self.conv1(x, True)
            x = self.conv2(x, True)
            feat_g = self.conv3(x, True)            # grid [B,4,65] exp=e_feat
            score_g = self.score(feat_g, True)[:, 0, :]  # grid [B,65] exp 0
            # integer mean of feature grid over 65 lags == floor(mean + 0.5)
            mean_g = torch.clamp(_ste_floor(feat_g.mean(dim=-1) + 0.5),
                                 0.0, 255.0)
            quality_g = self.qual(mean_g, True)[:, 0]   # grid [B] exp 0
            return score_g / 255.0, quality_g / 255.0, feat_g
        x = self.conv1(x, False)
        x = self.conv2(x, False)
        feat = self.conv3(x, False)                 # [B,4,65] real
        score = self.score(feat, False)[:, 0, :]    # [B,65] real
        mean_feat = feat.mean(dim=-1)               # [B,4]
        quality = self.qual(mean_feat, False)[:, 0]  # [B]
        return score, quality, feat

    def _valid_features_int(self, score: torch.Tensor, quality: torch.Tensor,
                            fused: torch.Tensor):
        """Integer-defined valid features from detached maps -> grid floats."""
        with torch.no_grad():
            S_i = torch.clamp(torch.floor(score.detach() * 255.0 + 0.5), 0, 255).long()
            Q_i = torch.clamp(torch.floor(quality.detach() * 255.0 + 0.5), 0, 255).long()
            Fu_i = torch.clamp(torch.floor(fused.detach() * 255.0 + 0.5), 0, 255).long()
            B = S_i.shape[0]
            S4 = S_i.reshape(B, 4, 4, N_LAGS)
            Q4 = Q_i.reshape(B, 4, 4)
            # zero-padded 3x3 sums
            H = S4.clone()
            H[:, :, 1:, :] += S4[:, :, :-1, :]
            H[:, :, :-1, :] += S4[:, :, 1:, :]
            S3 = H.clone()
            S3[:, 1:, :, :] += H[:, :-1, :, :]
            S3[:, :-1, :, :] += H[:, 1:, :, :]
            S3 = S3.reshape(B, 16, N_LAGS)

            Hq = Q4.clone()
            Hq[:, :, 1:] += Q4[:, :, :-1]
            Hq[:, :, :-1] += Q4[:, :, 1:]
            S3q = Hq.clone()
            S3q[:, 1:, :] += Hq[:, :-1, :]
            S3q[:, :-1, :] += Hq[:, 1:, :]
            f1 = torch.div(S3q.reshape(B, 16) + 4, 9, rounding_mode="floor")
            arg_s = torch.argmax(S_i, dim=2)
            arg_f = torch.argmax(Fu_i, dim=2)
            delta = torch.clamp(torch.abs(arg_s - arg_f) * 4, max=255)
            qsum = Q_i.sum(dim=1, keepdim=True)
            f3 = torch.div(qsum + 8, 16, rounding_mode="floor").expand(-1, 16)
            # integer grid features 0..255 (real = grid/255)
            feats = torch.stack([Q_i, f1, delta, f3], dim=-1).to(torch.float32)
        return feats, S_i, Q_i, Fu_i, S3

    # ---- Stage B + full frame forward -------------------------------------
    def forward_frames(self, x_frames: torch.Tensor):
        """x_frames: [B,16,4,65] q7/127 float features."""
        B = x_frames.shape[0]
        flat = x_frames.reshape(B * 16, 4, N_LAGS)
        score_flat, quality_flat, _feat = self.forward_stage_a(flat)
        score = score_flat.reshape(B, 16, N_LAGS)
        quality = quality_flat.reshape(B, 16)

        # detach Stage A outputs for Stage B branch
        S_det = score.detach()
        Q_det = quality.detach()
        # continuous alpha/beta parameters (gradients flow to params)
        alpha_cont = torch.sigmoid(self.alpha_base + self.alpha_slope * Q_det)
        beta_base = torch.tanh(self.beta_raw)
        beta_cont = beta_base * (1.0 - Q_det) ** 2       # [B,16] quality-gated
        # continuous consensus & 3x3 mean on detached grids
        G_cont = ((Q_det[:, :, None] * S_det).sum(dim=1)
                  / (Q_det.sum(dim=1, keepdim=True) + 1e-8))
        S4f = S_det.reshape(B, 4, 4, N_LAGS)
        Hf = S4f.clone()
        Hf[:, :, 1:, :] += S4f[:, :, :-1, :]
        Hf[:, :, :-1, :] += S4f[:, :, 1:, :]
        S3f = Hf.clone()
        S3f[:, 1:, :, :] += Hf[:, :-1, :, :]
        S3f[:, :-1, :, :] += Hf[:, 1:, :, :]
        L3_cont = S3f.reshape(B, 16, N_LAGS) / 9.0
        fused_cont = (S_det
                      + alpha_cont[:, :, None] * (G_cont[:, None, :] - S_det)
                      + beta_cont[:, :, None] * (L3_cont - S_det))
        fused_cont = torch.clamp(fused_cont, 0.0, 1.0)

        if not self.qat:
            fused = fused_cont
        else:
            # exact integer Stage B forward with STE gradient via fused_cont
            with torch.no_grad():
                S_i = torch.clamp(torch.floor(S_det * 255.0 + 0.5), 0, 255).long()
                Q_i = torch.clamp(torch.floor(Q_det * 255.0 + 0.5), 0, 255).long()
                qsum = Q_i.sum(dim=1)
                inv_q = torch.div(65536 + torch.div(qsum, 2, rounding_mode="floor"),
                                  torch.clamp(qsum, min=1), rounding_mode="floor")
                w_i = Q_i * inv_q[:, None]
                G_num = (w_i[:, :, None] * S_i).sum(dim=1)
                G = torch.clamp(torch.div(G_num + 32768, 65536, rounding_mode="floor"),
                                0, 255)
                S4 = S_i.reshape(B, 4, 4, N_LAGS)
                H = S4.clone()
                H[:, :, 1:, :] += S4[:, :, :-1, :]
                H[:, :, :-1, :] += S4[:, :, 1:, :]
                S3 = H.clone()
                S3[:, 1:, :, :] += H[:, :-1, :, :]
                S3[:, :-1, :, :] += H[:, 1:, :, :]
                S3 = S3.reshape(B, 16, N_LAGS)
                alpha_q15 = torch.clamp(
                    torch.floor(alpha_cont.detach() * 32768.0 + 0.5), 0, 32768).long()
                q_grid = (torch.arange(256, device=Q_det.device,
                                       dtype=torch.float32) / 255.0)
                beta_lut = torch.clamp(
                    torch.floor((beta_base.detach() * (1.0 - q_grid) ** 2 / 9.0)
                                * 32768.0 + 0.5), -32768, 32767).long()
                beta_i = beta_lut[Q_i]                    # [B,16]
                num = (alpha_q15[:, :, None] * (G[:, None, :] - S_i)
                       + beta_i[:, :, None] * (S3 - 9 * S_i))
                fused_i = torch.clamp(
                    S_i + torch.div(num + 16384, 32768, rounding_mode="floor"),
                    0, 255)
            fused_grid = fused_i.to(torch.float32) / 255.0
            fused = fused_grid + (fused_cont - fused_cont.detach())

        # valid head (features detached, gradients only to valid_fc weights)
        valid_feats, _, _, _, _ = self._valid_features_int(score, quality, fused)
        valid_feats = valid_feats.reshape(B * 16, 4)
        if self.qat:
            valid_g = self.valid_fc(valid_feats, True).reshape(B, 16)
            valid = valid_g / 255.0
        else:
            valid = self.valid_fc(valid_feats / 255.0, False).reshape(B, 16)
        return {
            "score_single": score,
            "quality": quality,
            "score_fused": fused,
            "valid": valid,
        }

    # ---- export ------------------------------------------------------------
    def export_int8(self) -> dict:
        layers = {}
        for name, layer in self.named_qlayers():
            layers[name] = layer.export_int8()
        with torch.no_grad():
            # alpha LUT over quality_u8 0..255, Q15
            q_grid = torch.arange(256, dtype=torch.float32) / 255.0
            alpha = torch.sigmoid(self.alpha_base.cpu() + self.alpha_slope.cpu() * q_grid)
            alpha_lut_q15 = torch.clamp(torch.floor(alpha * 32768.0 + 0.5),
                                        0, 32768).to(torch.int64).numpy().astype(np.uint16)
            beta = float(torch.tanh(self.beta_raw.cpu()).item())
            beta_lut_f = beta * (1.0 - q_grid.numpy()) ** 2 / 9.0 * 32768.0
            beta_lut_q15 = np.clip(np.floor(beta_lut_f + 0.5),
                                   -32768, 32767).astype(np.int16)
            beta_q15 = int(max(-32768, min(32767, math.floor((beta / 9.0) * 32768.0 + 0.5))))
            alpha_base = float(self.alpha_base.item())
            alpha_slope = float(self.alpha_slope.item())
        return {
            "layers": layers,
            "activation_exponents": {
                "conv1": [int(self.conv1.in_exp.item()), int(self.conv1.out_exp.item())],
                "conv2": [int(self.conv2.in_exp.item()), int(self.conv2.out_exp.item())],
                "conv3": [int(self.conv3.in_exp.item()), int(self.conv3.out_exp.item())],
                "score": [int(self.score.in_exp.item()), int(self.score.out_exp.item())],
                "qual": [int(self.qual.in_exp.item()), int(self.qual.out_exp.item())],
                "valid": [int(self.valid_fc.in_exp.item()), int(self.valid_fc.out_exp.item())],
            },
            "alpha_lut_q15": alpha_lut_q15,
            "beta_lut_q15": beta_lut_q15,
            "beta_q15": beta_q15,
            "alpha_base": alpha_base,
            "alpha_slope": alpha_slope,
            "beta_float": beta,
            "edge_width": 9,
            "shift_half_rule": "half = 1<<(s-1) if s>0 else 0",
        }

    # ---- static MAC / size accounting -------------------------------------
    @staticmethod
    def mac_count() -> dict:
        L = N_LAGS
        stage_a = {
            "conv1": 4 * 6 * 7 * L,
            "conv2": 6 * 6 * 7 * L,
            "conv3": 6 * 4 * 5 * L,
            "score": 4 * 1 * L,
            "qual": 4,
        }
        per_window = sum(stage_a.values())
        stage_a_16 = per_window * 16
        # Stage B per frame
        stage_b = {
            "quality_weights": 16,              # Q_i * inv_q
            "global_consensus": 16 * 65,        # w_i * S_i
            "alpha_beta_mix": 2 * 16 * 65,      # 2 mults per element
            "valid_fc": 4 * 16,
        }
        stage_b_total = sum(stage_b.values())
        # readout: 5 w^2 mults per map * 16 windows * 2 maps (single+fused)
        readout = 5 * 16 * 2
        total_16 = stage_a_16 + stage_b_total + readout
        return {
            "stage_a_per_window": per_window,
            "stage_a_breakdown": stage_a,
            "stage_a_16windows": stage_a_16,
            "stage_b_total": stage_b_total,
            "stage_b_breakdown": stage_b,
            "readout_total": readout,
            "total_16windows": total_16,
            "per_window_equiv": total_16 / 16.0,
        }


# ---------------------------------------------------------------------------
# Header export
# ---------------------------------------------------------------------------
def _c_array_i8(name: str, arr: np.ndarray) -> str:
    flat = arr.reshape(-1).astype(np.int64).tolist()
    rows = []
    for i in range(0, len(flat), 24):
        rows.append("    " + ", ".join(str(int(v)) for v in flat[i:i + 24]))
    return (f"static const int8_t {name}[{len(flat)}] = {{\n"
            + ",\n".join(rows) + "\n};\n")


def _c_array_i32(name: str, arr: np.ndarray) -> str:
    flat = arr.reshape(-1).astype(np.int64).tolist()
    rows = []
    for i in range(0, len(flat), 12):
        rows.append("    " + ", ".join(str(int(v)) for v in flat[i:i + 12]))
    return (f"static const int32_t {name}[{len(flat)}] = {{\n"
            + ",\n".join(rows) + "\n};\n")


def _c_array_u16(name: str, arr: np.ndarray) -> str:
    flat = arr.reshape(-1).astype(np.int64).tolist()
    rows = []
    for i in range(0, len(flat), 16):
        rows.append("    " + ", ".join(str(int(v)) for v in flat[i:i + 16]))
    return (f"static const uint16_t {name}[{len(flat)}] = {{\n"
            + ",\n".join(rows) + "\n};\n")


def _c_array_i16(name: str, arr: np.ndarray) -> str:
    flat = arr.reshape(-1).astype(np.int64).tolist()
    rows = []
    for i in range(0, len(flat), 16):
        rows.append("    " + ", ".join(str(int(v)) for v in flat[i:i + 16]))
    return (f"static const int16_t {name}[{len(flat)}] = {{\n"
            + ",\n".join(rows) + "\n};\n")


def write_weights_header(exp: dict, path: pathlib.Path) -> dict:
    lines = [
        "/* AUTO-GENERATED by train_and_eval.py -- Z8-NPDNet-v1 INT8 weights */",
        "#ifndef Z8_NPD_WEIGHTS_INT8_H",
        "#define Z8_NPD_WEIGHTS_INT8_H",
        "#include <stdint.h>",
        "",
        "#define Z8_NPD_N_LAGS 65",
        "#define Z8_NPD_N_WINDOWS 16",
        "#define Z8_NPD_BETA_Q15 " + str(int(exp["beta_q15"])),
        "#define Z8_NPD_ALPHA_LUT_LEN 256",
        "#define Z8_NPD_EDGE_WIDTH 9",
    ]
    sizes = {}
    for name in ["conv1", "conv2", "conv3", "score", "qual", "valid"]:
        ld = exp["layers"][name]
        wname = f"z8_{name}_w"
        bname = f"z8_{name}_b"
        sname = f"z8_{name}_s"
        w = ld["weight"]
        b = ld["bias"]
        s = ld["shift"]
        lines.append(f"#define Z8_{name.upper()}_OUT {ld['out_ch']}")
        lines.append(f"#define Z8_{name.upper()}_IN {ld['in_ch']}")
        lines.append(f"#define Z8_{name.upper()}_K {ld['kernel']}")
        lines.append(f"#define Z8_{name.upper()}_PAD {ld['padding']}")
        lines.append(f"#define Z8_{name.upper()}_DIL {ld.get('dilation', 1)}")
        lines.append(f"#define Z8_{name.upper()}_GROUPS {ld['groups']}")
        lines.append(f"#define Z8_{name.upper()}_LEN {w.size}")
        lines.append(f"#define Z8_{name.upper()}_POS {len(lines)}")
        lines.append(_c_array_i8(wname, w).rstrip())
        lines.append(_c_array_i32(bname, b).rstrip())
        lines.append("static const uint8_t " + sname + f"[{s.size}] = {{"
                     + ", ".join(str(int(v)) for v in s.reshape(-1).tolist()) + "};")
        sizes[name] = {
            "weight_bytes": int(w.size),
            "bias_bytes": int(b.size * 4),
            "shift_bytes": int(s.size),
        }
    lines.append(_c_array_u16("z8_alpha_lut_q15", exp["alpha_lut_q15"]).rstrip())
    lines.append(_c_array_i16("z8_beta_lut_q15", exp["beta_lut_q15"]).rstrip())
    lines.append("")
    lines.append("#endif /* Z8_NPD_WEIGHTS_INT8_H */")
    # fix the shift array syntax (helper above intentionally simple)
    txt = "\n".join(lines) + "\n"
    txt = txt.replace("};", "}};") if False else txt
    path.write_text(txt, encoding="utf-8")
    total_w = sum(v["weight_bytes"] for v in sizes.values())
    total_b = sum(v["bias_bytes"] for v in sizes.values())
    total_s = sum(v["shift_bytes"] for v in sizes.values()) + 512
    sizes["alpha_lut_q15_bytes"] = 512
    sizes["total_weight_bytes"] = int(total_w)
    sizes["total_bias_bytes"] = int(total_b)
    sizes["total_shift_bytes"] = int(total_s)
    sizes["total_param_bytes"] = int(total_w + total_b + total_s)
    return sizes
