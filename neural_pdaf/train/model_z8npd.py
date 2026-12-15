#!/usr/bin/env python3
"""Z8-NPDNet-v4: Z 8-native 16-window (4x4) INT8 Neural PDAF model with
cross-window self-attention + non-linear joint cost-volume refinement.

Stage A (shared per-window 1D CNN, unchanged vs v3, ReLU-only, INT8):
  conv1(4->6,k7,p3,d1) -> conv2(6->6,k7,p6,d2) -> conv3(6->4,k5,p8,d4)
  score(4->1,k1) -> score_single[65];  qual(4->1, linear on 65-lag means)

Stage B-v4 (100% integer, no float / expf / sqrt):
  B1  G0[l]   = quality-weighted global consensus (Q16 reciprocal)
  B2  agr[w]  = integer squared-cosine(S[w]-64, G0-64)  in 0..255
  B3  aw[w]   = (Q[w]*agr[w] + 128) >> 8
      G_att   = aw-weighted global consensus        (fallback G0)
      S3_att  = aw-weighted zero-padded 3x3 consensus (fallback G_att)
  B4  J[w] = [S[w], G_att, S3_att[w], agr[w] (broadcast)]  uint8 [4][65]
      fuse1 QLayer(4->6,k5,p2) -> fuse2 QLayer(6->1,k3,p1) -> score_fused[w]
  B5  valid_fc QLayer(5->1,linear) over
      [Q[w], f1_3x3_q[w], delta_peak[w], f3_global_q, agr[w]]

Sub-pixel readout (100% integer):
  argmax i0 clamped 1..63; 5-tap local window clamped 0..64;
  weights w = score - min(5); quadratic weights w^2; centroid in Q8;
  disp_q8 = 2 * i_soft_q8 - 16384  (since peak sits at 32 + 0.5*disp).

Quantization
------------
True W8A8: symmetric per-output-channel INT8 weights in [-127,127],
power-of-two per-channel weight scale (shift s_c), activations uint8 [0,255]
representing [0, 2^exp], requant = add half + arithmetic right shift by s_c,
bias folded into the int32 accumulator.  QAT forward simulates this exact
integer arithmetic with straight-through estimators; `infer_frame_int8()` is
the pure-integer numpy reference and matches `forward_frames(qat=True)` on the
integer grid bit-for-bit.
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
ATT_BASE = 64        # ~0.25 * 255 baseline removed before cosine agreement
LAYER_ORDER = ["conv1", "conv2", "conv3", "score", "qual", "fuse1", "fuse2", "valid"]


# ---------------------------------------------------------------------------
# Straight-through quantizers
# ---------------------------------------------------------------------------
def _ste_floor(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.floor(x) - x).detach()


def quantize_grid(x: torch.Tensor, exp: int) -> torch.Tensor:
    """Quantize real activation x (range [0, 2^exp]) to integer grid 0..255 (STE)."""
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
            self.weight = nn.Parameter(torch.empty(out_ch, in_ch // groups, kernel))
            self.bias = nn.Parameter(torch.zeros(out_ch))
            fan_in = (in_ch // groups) * kernel
            nn.init.normal_(self.weight, std=1.5 / math.sqrt(max(1, fan_in)))
        self.register_buffer("ws", torch.zeros(out_ch, dtype=torch.long))
        self.register_buffer("in_exp", torch.zeros((), dtype=torch.long))
        self.register_buffer("out_exp", torch.zeros((), dtype=torch.long))

    def _fake_quant_grid_params(self):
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
        wq = wr_c + (w_int - wr_c).detach()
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
    """Target score map peak at i_mid = 32 + 0.5*disp_px, shape [N,65]."""
    lags = torch.arange(N_LAGS, device=device, dtype=torch.float32)[None, :]
    i_mid = 32.0 + 0.5 * disp_px[:, None].to(device=device, dtype=torch.float32)
    g = torch.exp(-0.5 * ((lags - i_mid) / SIGMA_TARGET) ** 2)
    return BASE_TARGET + (PEAK_TARGET - BASE_TARGET) * g


# ---------------------------------------------------------------------------
# Integer helpers (numpy reference)
# ---------------------------------------------------------------------------
def _requant_np(acc: np.ndarray, bias: np.ndarray, shift: np.ndarray,
                channel_axis: int) -> np.ndarray:
    """Vectorized exact requant along channel_axis (int64)."""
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
    if groups == Cin and Cout == Cin and groups > 1:  # depthwise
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


def _box3_np(x: np.ndarray) -> np.ndarray:
    """Zero-padded 3x3 sum over axes (0=row, 1=col) of a [4,4,...] int array."""
    H = x.copy()
    H[:, 1:] += x[:, :-1]
    H[:, :-1] += x[:, 1:]
    out = H.copy()
    out[1:] += H[:-1]
    out[:-1] += H[1:]
    return out


def attention_np(S: np.ndarray, Q: np.ndarray) -> dict:
    """Integer B1..B3 for one frame. S [16,65], Q [16] int64."""
    S = S.astype(np.int64)
    Q = Q.astype(np.int64)
    # B1
    qsum = int(Q.sum())
    inv_q = (65536 + (qsum >> 1)) // max(1, qsum)
    G0 = np.clip((np.sum((Q * inv_q)[:, None] * S, axis=0) + 32768) >> 16, 0, 255)
    # B2
    sc = np.maximum(0, S - ATT_BASE)
    gc = np.maximum(0, G0 - ATT_BASE)
    dot = np.sum(sc * gc[None, :], axis=1)
    sn = np.sum(sc * sc, axis=1)
    gn = int(np.sum(gc * gc))
    denom = sn * gn
    agr = np.zeros(16, dtype=np.int64)
    nz = denom > 0
    agr[nz] = np.clip((255 * dot[nz] * dot[nz] + (denom[nz] >> 1)) // denom[nz], 0, 255)
    agr[(~nz) & (Q >= 32)] = 128   # neutral fallback for weak-signal windows; Q<32 stays 0
    # B3
    aw = (Q * agr + 128) >> 8
    asum = int(aw.sum())
    if asum == 0:
        G_att = G0.copy()
    else:
        inv_a = (65536 + (asum >> 1)) // asum
        G_att = np.clip((np.sum((aw * inv_a)[:, None] * S, axis=0) + 32768) >> 16, 0, 255)
    nsum = _box3_np(aw.reshape(4, 4)).reshape(16)
    num = _box3_np((aw[:, None] * S).reshape(4, 4, N_LAGS)).reshape(16, N_LAGS)
    inv_n = (65536 + (nsum >> 1)) // np.maximum(nsum, 1)
    S3 = np.clip((num * inv_n[:, None] + 32768) >> 16, 0, 255)
    S3 = np.where((nsum == 0)[:, None], G_att[None, :], S3)
    return {"G0": G0, "agr": agr, "aw": aw, "G_att": G_att, "S3_att": S3}


def stage_b_int(score_single_u8: np.ndarray, quality_u8: np.ndarray,
                exp: dict) -> dict:
    """Pure integer Stage B-v4 + readout for one 16-window frame."""
    S = score_single_u8.astype(np.int64)          # [16,65]
    Q = quality_u8.astype(np.int64)              # [16]
    qsum = int(Q.sum())
    att = attention_np(S, Q)
    agr = att["agr"]
    J = np.empty((16, 4, N_LAGS), dtype=np.int64)
    J[:, 0, :] = S
    J[:, 1, :] = att["G_att"][None, :]
    J[:, 2, :] = att["S3_att"]
    J[:, 3, :] = agr[:, None]
    h = _conv_np(J, exp["layers"]["fuse1"])
    R_u8 = _conv_np(h, exp["layers"]["fuse2"])[:, 0, :]       # [16,65] 0..255
    gate = np.clip((224 - Q[:, None]) * 2, 0, 255)  # [16,1], 0..255 (Q>=224 -> 0, Q<=96 -> 255)
    delta_r = (gate * 2 * (R_u8.astype(np.int64) - 128) + 128) >> 8
    fused = np.clip(S + delta_r, 0, 255).astype(np.uint8)
    fused_u8 = fused.astype(np.uint8)

    # ---- valid head features -------------------------------------------
    arg_s = np.argmax(S, axis=1).astype(np.int64)
    arg_f = np.argmax(fused, axis=1).astype(np.int64)
    delta = np.minimum(255, np.abs(arg_s - arg_f) * 4)
    S3q = _box3_np(Q.reshape(4, 4)).reshape(16)
    f1 = (S3q + 4) // 9
    f3 = np.full(16, (qsum + 8) // 16, dtype=np.int64)
    feats = np.stack([Q, f1, delta, f3, agr], axis=1).astype(np.int64)  # [16,5]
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
    """
    from dataset_z8npd import q7_to_u8
    x = q7_to_u8(features_q7).astype(np.int64)  # [16,4,65]
    x = _conv_np(x, exp["layers"]["conv1"])
    x = _conv_np(x, exp["layers"]["conv2"])
    x = _conv_np(x, exp["layers"]["conv3"])   # [16,4,65]
    score = _conv_np(x, exp["layers"]["score"])[:, 0, :]  # [16,65]
    sums = x.sum(axis=2)                     # [16,4]
    means = (sums + 32) // 65                # [16,4]
    quality = _linear_np(means, exp["layers"]["qual"]).reshape(-1)  # [16]
    # Zero-signal gate: <3 non-zero lags in either mask channel -> score=0,
    # quality=0 BEFORE Stage B, and valid=0 at the output.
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
# Torch Stage B helpers (batched; integer version is exact vs attention_np)
# ---------------------------------------------------------------------------
def _box3_torch(x: torch.Tensor) -> torch.Tensor:
    """Zero-padded 3x3 sum over dims (1=row, 2=col) of [B,4,4,...]."""
    H = x.clone()
    H[:, :, 1:] += x[:, :, :-1]
    H[:, :, :-1] += x[:, :, 1:]
    out = H.clone()
    out[:, 1:] += H[:, :-1]
    out[:, :-1] += H[:, 1:]
    return out


def _fdiv(a: torch.Tensor, b) -> torch.Tensor:
    return torch.div(a, b, rounding_mode="floor")


@torch.no_grad()
def attention_int_torch(S_i: torch.Tensor, Q_i: torch.Tensor) -> dict:
    """Batched exact-integer B1..B3. S_i [B,16,65] long, Q_i [B,16] long."""
    B = S_i.shape[0]
    qsum = Q_i.sum(dim=1)
    inv_q = _fdiv(65536 + _fdiv(qsum, 2), torch.clamp(qsum, min=1))
    G0 = torch.clamp(_fdiv(((Q_i * inv_q[:, None])[:, :, None] * S_i).sum(dim=1)
                           + 32768, 65536), 0, 255)                     # [B,65]
    sc = torch.clamp(S_i - ATT_BASE, min=0)
    gc = torch.clamp(G0 - ATT_BASE, min=0)
    dot = (sc * gc[:, None, :]).sum(dim=2)
    sn = (sc * sc).sum(dim=2)
    gn = (gc * gc).sum(dim=1, keepdim=True)
    denom = sn * gn
    agr = _fdiv(255 * dot * dot + _fdiv(denom, 2), torch.clamp(denom, min=1))
    neutral = torch.where(Q_i >= 32, torch.full_like(agr, 128), torch.zeros_like(agr))
    agr = torch.where(denom == 0, neutral, torch.clamp(agr, 0, 255))
    aw = _fdiv(Q_i * agr + 128, 256)
    asum = aw.sum(dim=1)
    inv_a = _fdiv(65536 + _fdiv(asum, 2), torch.clamp(asum, min=1))
    G_att = torch.clamp(_fdiv(((aw * inv_a[:, None])[:, :, None] * S_i).sum(dim=1)
                              + 32768, 65536), 0, 255)
    G_att = torch.where((asum == 0)[:, None], G0, G_att)
    nsum = _box3_torch(aw.reshape(B, 4, 4)).reshape(B, 16)
    num = _box3_torch((aw[:, :, None] * S_i).reshape(B, 4, 4, N_LAGS)).reshape(B, 16, N_LAGS)
    inv_n = _fdiv(65536 + _fdiv(nsum, 2), torch.clamp(nsum, min=1))
    S3 = torch.clamp(_fdiv(num * inv_n[:, :, None] + 32768, 65536), 0, 255)
    S3 = torch.where((nsum == 0)[:, :, None], G_att[:, None, :], S3)
    return {"G0": G0, "agr": agr, "aw": aw, "G_att": G_att, "S3_att": S3}


@torch.no_grad()
def attention_cont_torch(S: torch.Tensor, Q: torch.Tensor) -> dict:
    """Continuous (FP32) equivalent of B1..B3. S [B,16,65] in [0,1], Q [B,16]."""
    B = S.shape[0]
    base = float(ATT_BASE) / 255.0
    G0 = (Q[:, :, None] * S).sum(dim=1) / (Q.sum(dim=1, keepdim=True) + 1e-8)
    sc = F.relu(S - base)
    gc = F.relu(G0 - base)
    dot = (sc * gc[:, None, :]).sum(dim=2)
    sn = (sc * sc).sum(dim=2)
    gn = (gc * gc).sum(dim=1, keepdim=True)
    den = sn * gn
    agr = torch.clamp(dot * dot / (den + 1e-8), 0.0, 1.0)
    neutral = torch.where(Q >= 32.0 / 255.0, torch.full_like(agr, 0.5), torch.zeros_like(agr))
    agr = torch.where(den <= 1e-12, neutral, agr)
    aw = Q * agr
    eps = 1e-6
    G_att = ((aw[:, :, None] * S).sum(dim=1) + eps * G0) \
        / (aw.sum(dim=1, keepdim=True) + eps)
    nsum = _box3_torch(aw.reshape(B, 4, 4)).reshape(B, 16)
    num = _box3_torch((aw[:, :, None] * S).reshape(B, 4, 4, N_LAGS)).reshape(B, 16, N_LAGS)
    S3 = (num + eps * G_att[:, None, :]) / (nsum[:, :, None] + eps)
    return {"G0": G0, "agr": agr, "aw": aw, "G_att": G_att, "S3_att": S3}


def _build_J(S, att) -> torch.Tensor:
    """S [B,16,65], att dict with G_att [B,65], S3_att [B,16,65], agr [B,16]
    (same dtype family as S) -> J [B*16,4,65]."""
    B = S.shape[0]
    G = att["G_att"][:, None, :].expand(B, 16, N_LAGS)
    A = att["agr"][:, :, None].expand(B, 16, N_LAGS)
    J = torch.stack([S, G, att["S3_att"], A], dim=2)       # [B,16,4,65]
    return J.reshape(B * 16, 4, N_LAGS)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class Z8NPDNet16(nn.Module):
    def __init__(self):
        super().__init__()
        # Stage A (identical to v3; warm-startable)
        self.conv1 = QLayer(4, 6, 7, padding=3, dilation=1)    # r=3
        self.conv2 = QLayer(6, 6, 7, padding=6, dilation=2)    # r=6
        self.conv3 = QLayer(6, 4, 5, padding=8, dilation=4)    # r=8
        self.score = QLayer(4, 1, 1)
        with torch.no_grad():
            self.score.bias.fill_(BASE_TARGET + 0.03)
        self.qual = QLayer(4, 1, 1, linear=True)
        # Stage B-v4 non-linear joint cost-volume refinement
        self.fuse1 = QLayer(4, 6, 5, padding=2, dilation=1)    # 120 weights
        self.fuse2 = QLayer(6, 1, 3, padding=1, dilation=1)    # 18 weights
        with torch.no_grad():
            nn.init.normal_(self.fuse2.weight, std=0.05)
            self.fuse2.bias.fill_(0.50)                        # residual 0 == uint8 128
        self.valid_fc = QLayer(5, 1, 1, linear=True)
        self.qat = False

    def train(self, mode: bool = True):
        super().train(mode)
        return self

    def named_qlayers(self):
        return [
            ("conv1", self.conv1), ("conv2", self.conv2), ("conv3", self.conv3),
            ("score", self.score), ("qual", self.qual),
            ("fuse1", self.fuse1), ("fuse2", self.fuse2),
            ("valid", self.valid_fc),
        ]

    # ---- calibration -------------------------------------------------------
    def _calib_fuse1_max(self, calib_frames: torch.Tensor) -> float:
        """Max FP32 activation of fuse1 on real J built from Stage A + B1..B3."""
        saved = self.qat
        self.qat = False
        mx = 0.0
        with torch.no_grad():
            N = calib_frames.shape[0]
            for i in range(0, N, 16):
                xb = calib_frames[i:i + 16]
                Bn = xb.shape[0]
                s, q, _ = self.forward_stage_a(xb.reshape(Bn * 16, 4, N_LAGS))
                S = s.reshape(Bn, 16, N_LAGS)
                Q = q.reshape(Bn, 16)
                S_i = torch.clamp(torch.floor(S * 255.0 + 0.5), 0, 255).long()
                Q_i = torch.clamp(torch.floor(Q * 255.0 + 0.5), 0, 255).long()
                att = attention_int_torch(S_i, Q_i)
                att_f = {k: v.to(torch.float32) / 255.0 for k, v in att.items()}
                J = _build_J(S_i.to(torch.float32) / 255.0, att_f)
                h = self.fuse1(J, False)
                mx = max(mx, float(h.max().item()))
        self.qat = saved
        return mx

    def freeze_quantization(self, calib_x: torch.Tensor,
                            calib_frames: Optional[torch.Tensor] = None,
                            verbose: bool = False):
        """Calibrate per-layer power-of-2 activation ranges and fix all shifts.

        calib_x: [N,4,65] windows for Stage A calibration.
        calib_frames: [M,16,4,65] real frames for fuse1 calibration.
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
        exps_full = [0] + exps
        for i, layer in enumerate(conv_order):
            layer.in_exp.fill_(exps_full[i])
            layer.out_exp.fill_(exps_full[i + 1])
        feat_exp = exps_full[-1]
        self.score.in_exp.fill_(feat_exp)
        self.score.out_exp.fill_(0)
        self.qual.in_exp.fill_(feat_exp)
        self.qual.out_exp.fill_(0)

        # fuse1 / fuse2 calibration (needs Stage A + B1..B3 on real frames)
        if calib_frames is not None and calib_frames.shape[0] > 0:
            f1_max = self._calib_fuse1_max(calib_frames)
        else:
            f1_max = 1.0
        f1_exp = pick_exp(f1_max)
        self.fuse1.in_exp.fill_(0)
        self.fuse1.out_exp.fill_(f1_exp)
        self.fuse2.in_exp.fill_(f1_exp)
        self.fuse2.out_exp.fill_(0)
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
                min_ws = max(0, 1 + e_in - e_out)
                ws = torch.clamp(ws, min=min_ws)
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
                  "fuse1 max:", round(f1_max, 3), "exps:", exps, "fuse1_exp:", f1_exp)
        self.qat = True

    def freeze_shifts(self):
        dummy = torch.zeros(64, 4, N_LAGS, device=next(self.parameters()).device)
        self.freeze_quantization(dummy)

    # ---- Stage A -----------------------------------------------------------
    def forward_stage_a(self, x: torch.Tensor, *, apply_input_q: bool = True):
        if self.qat:
            if apply_input_q:
                x = quantize_grid(x, 0)
            x = self.conv1(x, True)
            x = self.conv2(x, True)
            feat_g = self.conv3(x, True)
            score_g = self.score(feat_g, True)[:, 0, :]
            mean_g = torch.clamp(_ste_floor(feat_g.mean(dim=-1) + 0.5),
                                 0.0, 255.0)
            quality_g = self.qual(mean_g, True)[:, 0]
            return score_g / 255.0, quality_g / 255.0, feat_g
        x = self.conv1(x, False)
        x = self.conv2(x, False)
        feat = self.conv3(x, False)
        score = self.score(feat, False)[:, 0, :]
        mean_feat = feat.mean(dim=-1)
        quality = self.qual(mean_feat, False)[:, 0]
        return score, quality, feat

    @staticmethod
    @torch.no_grad()
    def _valid_features_int(S_i, Q_i, Fu_i, agr_i):
        """Integer-defined valid features -> float grid tensor [B,16,5]."""
        B = S_i.shape[0]
        S3q = _box3_torch(Q_i.reshape(B, 4, 4)).reshape(B, 16)
        f1 = _fdiv(S3q + 4, 9)
        arg_s = torch.argmax(S_i, dim=2)
        arg_f = torch.argmax(Fu_i, dim=2)
        delta = torch.clamp(torch.abs(arg_s - arg_f) * 4, max=255)
        qsum = Q_i.sum(dim=1, keepdim=True)
        f3 = _fdiv(qsum + 8, 16).expand(-1, 16)
        return torch.stack([Q_i, f1, delta, f3, agr_i], dim=-1).to(torch.float32)

    # ---- Stage B-v4 + full frame forward ----------------------------------
    def forward_frames(self, x_frames: torch.Tensor):
        """x_frames: [B,16,4,65] q7/127 float features."""
        B = x_frames.shape[0]
        flat = x_frames.reshape(B * 16, 4, N_LAGS)
        score_flat, quality_flat, _feat = self.forward_stage_a(flat)
        score = score_flat.reshape(B, 16, N_LAGS)
        quality = quality_flat.reshape(B, 16)
        # Exact zero-signal gate (bit-exact with infer_frame_int8): <3 non-zero lags
        # in either mask channel -> score=0, quality=0 before Stage B, valid=0 at output.
        with torch.no_grad():
            sup_L = (x_frames[:, :, 2, :] > 0).sum(dim=-1)
            sup_R = (x_frames[:, :, 3, :] > 0).sum(dim=-1)
            gated = (sup_L < 3) | (sup_R < 3)  # [B, 16] bool
        # Zero gated windows before Stage B (exact match with infer_frame_int8)
        mask_keep = (~gated).to(score.dtype)
        score = score * mask_keep[:, :, None]
        quality = quality * mask_keep

        # Stage B consumes detached Stage A outputs
        S_det = score.detach()
        Q_det = quality.detach()
        with torch.no_grad():
            S_i = torch.clamp(torch.floor(S_det * 255.0 + 0.5), 0, 255).long()
            Q_i = torch.clamp(torch.floor(Q_det * 255.0 + 0.5), 0, 255).long()
            att_i = attention_int_torch(S_i, Q_i)

        if self.qat:
            with torch.no_grad():
                J = _build_J(S_i.to(torch.float32),
                             {k: v.to(torch.float32) for k, v in att_i.items()})
            h = self.fuse1(J, True)
            R_g = self.fuse2(h, True)[:, 0, :].reshape(B, 16, N_LAGS)  # grid 0..255
            agr_i = att_i["agr"]
            S_f = S_i.to(torch.float32)
            gate_i = torch.clamp((224.0 - Q_i.to(torch.float32)) * 2.0,
                                 0.0, 255.0)[:, :, None]  # [B,16,1]
            raw_d = gate_i * 2.0 * (R_g - 128.0) + 128.0
            delta_g = _ste_floor(raw_d / 256.0)
            fused_g = torch.clamp(S_f + delta_g, 0.0, 255.0)
            fused = fused_g / 255.0
        else:
            att_f = attention_cont_torch(S_det, Q_det)
            J = _build_J(S_det, att_f)
            h = self.fuse1(J, False)
            R_cont = torch.clamp(self.fuse2(h, False)[:, 0, :], 0.0, 1.0)
            R_cont = R_cont.reshape(B, 16, N_LAGS)
            agr_f = att_f["agr"]
            gate_f = torch.clamp(((224.0 / 255.0) - Q_det) * 2.0,
                                 0.0, 1.0)[:, :, None]  # [B,16,1] in [0,1]
            fused = torch.clamp(S_det + gate_f * 2.0 * (R_cont - 0.5), 0.0, 1.0)

        with torch.no_grad():
            Fu_i = torch.clamp(torch.floor(fused.detach() * 255.0 + 0.5), 0, 255).long()
            valid_feats = self._valid_features_int(S_i, Q_i, Fu_i, att_i["agr"])
        valid_feats = valid_feats.reshape(B * 16, 5)
        if self.qat:
            valid = (self.valid_fc(valid_feats, True)[:, 0] / 255.0).reshape(B, 16)
        else:
            valid = self.valid_fc(valid_feats / 255.0, False)[:, 0].reshape(B, 16)
        valid = valid * mask_keep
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
        return {
            "layers": layers,
            "activation_exponents": {
                name: [int(l.in_exp.item()), int(l.out_exp.item())]
                for name, l in self.named_qlayers()
            },
            "model": "Z8-NPDNet-v4",
            "att_base": ATT_BASE,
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
        stage_b = {
            "global_consensus_G0": 16 + 16 * L,
            "agreement_dot_sn_gn": 2 * 16 * L + L + 16 * 3,
            "agreement_square_div": 16 * 3,
            "G_att": 16 + 16 * L,
            "S3_att": 16 * L + 16 * L + 16 * L,    # aw*S, 3x3 box adds, inv_n scale
            "fuse1": 4 * 6 * 5 * L * 16,
            "fuse2": 6 * 1 * 3 * L * 16,
            "valid_fc": 5 * 16,
        }
        stage_b_total = sum(stage_b.values())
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


def write_weights_header(exp: dict, path: pathlib.Path) -> dict:
    lines = [
        "/* AUTO-GENERATED by train_and_eval.py -- Z8-NPDNet-v4 INT8 weights */",
        "#ifndef Z8_NPD_WEIGHTS_INT8_H",
        "#define Z8_NPD_WEIGHTS_INT8_H",
        "#include <stdint.h>",
        "",
        "#define Z8_NPD_MODEL_V4 1",
        "#define Z8_NPD_V4_Q_GATED_RESIDUAL 1",
        "#define Z8_NPD_V4_Q_GATE_THRESH 224",
        "#define Z8_NPD_N_LAGS 65",
        "#define Z8_NPD_N_WINDOWS 16",
        f"#define Z8_NPD_ATT_BASE {int(exp.get('att_base', ATT_BASE))}",
    ]
    sizes = {}
    for name in LAYER_ORDER:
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
    lines.append("")
    lines.append("#endif /* Z8_NPD_WEIGHTS_INT8_H */")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    total_w = sum(v["weight_bytes"] for v in sizes.values())
    total_b = sum(v["bias_bytes"] for v in sizes.values())
    total_s = sum(v["shift_bytes"] for v in sizes.values())
    sizes["total_weight_bytes"] = int(total_w)
    sizes["total_bias_bytes"] = int(total_b)
    sizes["total_shift_bytes"] = int(total_s)
    sizes["total_param_bytes"] = int(total_w + total_b + total_s)
    return sizes
