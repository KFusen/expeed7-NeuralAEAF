#!/usr/bin/env python3
"""
pytorch_to_qdata.py -- PyTorch -> Nikon Z8 ``XM6NeuPro`` (qdata) compiler.

The compiler targets the **exact stock 384x256 three-section templates**, so
the metadata, the tile/block descriptors and the ELF3 post-processor contract
stay 100 % byte-identical to the shipped blobs.  Only the INT16 weight spans
and the six qparam lanes of every conv record are replaced:

    qdata_animal.bin   1,083,248 B   16 convs   people_0x1f  (0x1F slot)
    qdata_vehicle.bin  1,042,864 B   15 convs   bird_0x20    (0x20 slot)

Model contract (isomorphic to the stock graph)
----------------------------------------------
    input 3x256x384
    layer1  k3 s2 p1     layer2  k3 s2 p1     layer3  k3 s1 p1
    layer4  k3 s2 p1     layer5/6/7 k3 s1 p1  layer8  maxpool2
    layer9  k3 s1 p1     layer10/11/12 k3s1p1 layer13 1x1 head1 (24x16)
    layer16 maxpool2 on layer9 (route)        layer17/18 k3 s1 p1
    layer19 (people: k3 96ch)                 layer19/20 1x1 head2 (12x8)

    people_0x1f : 30 ch = 2 anchors * (5 + 10 keypoints)
    bird_0x20   : 26 ch = 2 anchors * (5 +  8 classes)

Quantization contract (silicon-verified CEVA NeuPro-S)
------------------------------------------------------
* Input is BGR in ``[0, 1]``, quantized as ``round(x_bgr / (1.01 / 32768.0))``
  (matching the float32 input scale at ``data+0x3F``).
* BN is folded into ``(W_fp32, b_fp32)`` for every trunk layer.
* Metadata, ``block_desc``, and the four stock scale lanes
  (``shift``, ``Scale``, ``aux=14``, ``a2``) stay 100 % byte-identical to the
  shipped template, preserving the exact scale identity::

      s_out[o] = s_acc[o] * 2^(shift[o] + 14 + a2[o]) / Scale[o]

* Weights are quantized on the stock scale grid with per-channel equivariant
  rescaling across trunk layers when needed, clamped to ``[-32767, 32767]``.
  ``Bias`` (int32, off1) and wrap-free ``(clip_min, clip_max)`` (lo16/hi16 of
  off2, via ``compute_safe_clips``) guarantee **0 signed int16 wraps**.
* Exact silicon forward op (simulated by ``run_qdata_int16`` and checked by
  ``simulate_int16_parity``)::

      s      = round((acc + Bias) / 2^shift)
      cl     = clamp(s, clip_min, clip_max)
      head   : y = round(cl * Scale / 2^(14 + a2));  logits = y * s_out
      trunk  : cl >= 0 -> round(cl * Scale / 2^(14 + a2))
               cl <  0 -> round(wrap_i16(round(cl * Scale / 2^14)) / 2^(3 + a2))

Usage
-----
    python pytorch_to_qdata.py --variant people_0x1f --out out.bin
    python pytorch_to_qdata.py --selftest
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import qdata_codec as qc  # noqa: E402

__all__ = [
    "Z8SkeletonNet", "PAFAuxHead", "ConvBNAct", "LayerQuant", "VariantSpec",
    "VARIANTS", "export_pytorch_to_qdata", "export_qdata_to_pytorch_fp32",
    "simulate_int16_parity", "run_qdata_int16", "fold_model",
    "load_stock_into_model", "stock_roundtrip", "template_path",
    "describe_variant",
]

NP2K_E7 = ROOT / "repos" / "expeed7-models" / "e7_weights" / "neupro_s"
STOCK_ANIMAL = NP2K_E7 / "qdata_animal.bin"
STOCK_VEHICLE = NP2K_E7 / "qdata_vehicle.bin"

LEAKY_SLOPE = 0.125


# --------------------------------------------------------------------------
# variant specifications -- stock channel widths and storage geometry
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class LayerSpec:
    num: int
    c_in: int
    c_out: int
    k: int
    stride: int
    pad: int
    trunk: bool          # True = Conv+BN+LeakyReLU, False = plain 1x1 head

    @property
    def name(self) -> str:
        return f"layer{self.num}-conv"

    @property
    def k_store(self) -> int:
        if self.k == 1:
            return 1
        return 4 if self.stride == 2 else 3


@dataclass(frozen=True)
class VariantSpec:
    name: str
    slot: str
    template: Path
    template_size: int
    n_conv: int
    keypoints: int
    n_classes: int
    anchors: Tuple[Tuple[int, int], ...]
    layers: Tuple[LayerSpec, ...]
    head1: int
    head2: int
    pool16_source: int = 9

    @property
    def out_channels(self) -> int:
        return 2 * (5 + self.n_classes)

    def layer(self, num: int) -> LayerSpec:
        for s in self.layers:
            if s.num == num:
                return s
        raise KeyError(f"{self.name}: no layer {num}")

    @property
    def head1_spec(self) -> LayerSpec:
        return self.layer(self.head1)

    @property
    def head2_spec(self) -> LayerSpec:
        return self.layer(self.head2)


def _L(num, cin, cout, k=3, s=1, p=1, trunk=True):
    return LayerSpec(num, cin, cout, k, s, p, trunk)


VARIANTS: Dict[str, VariantSpec] = {
    # 16 convs, animal template.  Head 1 = layer13 (30 ch, 24x16),
    # head 2 = layer20 (30 ch, 12x8), layer19 is the 96-ch 3x3 trunk conv.
    "people_0x1f": VariantSpec(
        name="people_0x1f", slot="0x1f", template=STOCK_ANIMAL,
        template_size=1_083_248, n_conv=16, keypoints=10, n_classes=10,
        anchors=((7, 7), (60, 60), (160, 140), (200, 200)),
        head1=13, head2=20,
        layers=(
            _L(1, 3, 16, s=2), _L(2, 16, 16, s=2), _L(3, 16, 16),
            _L(4, 16, 32, s=2), _L(5, 32, 32), _L(6, 32, 32), _L(7, 32, 64),
            _L(9, 64, 64), _L(10, 64, 64), _L(11, 64, 128), _L(12, 128, 128),
            _L(13, 128, 30, k=1, p=0, trunk=False),
            _L(17, 64, 64), _L(18, 64, 64), _L(19, 64, 96),
            _L(20, 96, 30, k=1, p=0, trunk=False),
        ),
    ),
    # 15 convs, vehicle template.  Head 1 = layer13 (26 ch, 24x16),
    # head 2 = layer19 (26 ch, 12x8) fed by layer18 (128 ch).
    "bird_0x20": VariantSpec(
        name="bird_0x20", slot="0x20", template=STOCK_VEHICLE,
        template_size=1_042_864, n_conv=15, keypoints=7, n_classes=8,
        anchors=((11, 11), (35, 35), (90, 90), (175, 175)),
        head1=13, head2=19,
        layers=(
            _L(1, 3, 16, s=2), _L(2, 16, 16, s=2), _L(3, 16, 16),
            _L(4, 16, 32, s=2), _L(5, 32, 32), _L(6, 32, 32), _L(7, 32, 64),
            _L(9, 64, 64), _L(10, 64, 64), _L(11, 64, 128), _L(12, 128, 128),
            _L(13, 128, 26, k=1, p=0, trunk=False),
            _L(17, 64, 64), _L(18, 64, 128),
            _L(19, 128, 26, k=1, p=0, trunk=False),
        ),
    ),
}


def template_path(variant: str) -> Path:
    return VARIANTS[variant].template


def describe_variant(variant: str) -> str:
    v = VARIANTS[variant]
    L = [f"variant {v.name} (slot {v.slot})",
         f"  template      : {v.template} ({v.template_size:,} B)",
         f"  convs         : {v.n_conv}",
         f"  output head   : {v.out_channels} ch = 2*(5+{v.n_classes}) "
         f"({v.keypoints} keypoints)",
         f"  anchors       : {v.anchors}",
         f"  layers        :"]
    for s in v.layers:
        L.append(f"    layer{s.num:<2d} {s.c_in:4d}->{s.c_out:<3d} k{s.k} "
                 f"s{s.stride} p{s.pad} {'trunk' if s.trunk else 'HEAD1x1'}")
    return "\n".join(L)


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
class ConvBNAct(nn.Module):
    """Conv2d(bias) + BatchNorm2d + LeakyReLU(0.125), the stock trunk cell.

    The 3x3 convolutions are built with ``padding=0`` and an explicit
    ``F.pad(x, (1, 1, 1, 1))`` in :meth:`forward`.  For the stride-2 stems this
    is mathematically identical to ``padding=1`` at even input sizes, and it
    matches the silicon contract exactly.
    """

    def __init__(self, c_in: int, c_out: int, k: int = 3, stride: int = 1,
                 padding: int = 1, slope: float = LEAKY_SLOPE):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, stride, 0, bias=True)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.LeakyReLU(slope, inplace=True)
        self.pad = 1 if k == 3 else 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad:
            x = F.pad(x, (1, 1, 1, 1))
        return self.act(self.bn(self.conv(x)))


class PAFAuxHead(nn.Module):
    """Training-only limb-offset (PAF) auxiliary head.

    Two lightweight 3x3 projectors are attached to ``layer12`` (fine grid) and
    to the last trunk feature before the coarse head.  They are never part of
    the exported qdata graph, so inference cost is exactly +0.0 ms.
    """

    def __init__(self, c_fine: int, c_coarse: int, keypoints: int,
                 hidden: int = 64):
        super().__init__()
        self.keypoints = keypoints
        self.fine = nn.Sequential(
            nn.Conv2d(c_fine, hidden, 3, 1, 1, bias=True),
            nn.LeakyReLU(LEAKY_SLOPE, inplace=True),
        )
        self.coarse = nn.Sequential(
            nn.Conv2d(c_coarse, hidden, 3, 1, 1, bias=True),
            nn.LeakyReLU(LEAKY_SLOPE, inplace=True),
        )
        self.out_fine = nn.Conv2d(hidden, 2 * keypoints, 1, bias=True)
        self.out_coarse = nn.Conv2d(hidden, 2 * keypoints, 1, bias=True)
        nn.init.zeros_(self.out_fine.weight)
        nn.init.zeros_(self.out_fine.bias)
        nn.init.zeros_(self.out_coarse.weight)
        nn.init.zeros_(self.out_coarse.bias)

    def forward(self, fine: torch.Tensor,
                coarse: torch.Tensor) -> List[torch.Tensor]:
        return [self.out_fine(self.fine(fine)),
                self.out_coarse(self.coarse(coarse))]


class Z8SkeletonNet(nn.Module):
    """Stock-isomorphic 384x256 skeleton network.

    The forward graph is exactly the shipped one: three stride-2 3x3 stems
    (stored as 4x4 phase slots), dense 3x3 body, ``layer8`` maxpool, head 1 at
    24x16, route of ``layer9`` through ``layer16`` maxpool, then the coarse
    branch and head 2 at 12x8.
    """

    def __init__(self, variant: str = "people_0x1f",
                 use_paf_aux: bool = True, paf_hidden: int = 64):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}; "
                             f"choose from {sorted(VARIANTS)}")
        self.variant = variant
        self.spec = VARIANTS[variant]
        self.use_paf_aux = bool(use_paf_aux)
        self.trunk = nn.ModuleDict()
        self.heads = nn.ModuleDict()
        for s in self.spec.layers:
            if s.trunk:
                self.trunk[f"layer{s.num}"] = ConvBNAct(
                    s.c_in, s.c_out, s.k, s.stride, s.pad)
            else:
                self.heads[f"layer{s.num}"] = nn.Conv2d(
                    s.c_in, s.c_out, 1, 1, 0, bias=True)
        if self.use_paf_aux:
            fine = self.spec.layer(12)
            coarse = self._coarse_paf_source()
            self.paf_aux = PAFAuxHead(fine.c_out, coarse.c_out,
                                      self.spec.keypoints, paf_hidden)
        else:
            self.paf_aux = None
        self._init_weights()

    # -- graph helpers ---------------------------------------------------
    def _coarse_paf_source(self) -> LayerSpec:
        """Last trunk conv feeding head 2 (layer18 bird / layer19 people)."""
        h2 = self.spec.head2
        prev = [s for s in self.spec.layers
                if s.trunk and s.num < h2]
        prev.sort(key=lambda s: s.num)
        return prev[-1]

    @property
    def trunk1_order(self) -> List[int]:
        return [1, 2, 3, 4, 5, 6, 7]

    @property
    def branch2_order(self) -> List[int]:
        h2 = self.spec.head2
        return [s.num for s in self.spec.layers
                if s.trunk and 16 < s.num < h2]

    @property
    def export_conv_names(self) -> List[str]:
        return [s.name for s in self.spec.layers]

    def conv_module(self, num: int) -> nn.Conv2d:
        s = self.spec.layer(num)
        if s.trunk:
            return self.trunk[f"layer{num}"].conv
        return self.heads[f"layer{num}"]

    # -- init ------------------------------------------------------------
    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=LEAKY_SLOPE,
                                        mode="fan_out", nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
                nn.init.zeros_(m.running_mean)
                nn.init.ones_(m.running_var)

    # -- forward ---------------------------------------------------------
    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        feats: Dict[str, torch.Tensor] = {}
        z = x
        for n in self.trunk1_order:
            z = self.trunk[f"layer{n}"](z)
            feats[f"layer{n}"] = z
        z = F.max_pool2d(z, 2, 2)                 # layer8-maxpool
        r = self.trunk["layer9"](z)               # route source
        feats["layer9"] = r
        h = r
        for n in (10, 11, 12):
            h = self.trunk[f"layer{n}"](h)
            feats[f"layer{n}"] = h
        head1 = self.heads[f"layer{self.spec.head1}"](h)
        # layer15-route + layer16-maxpool consume layer9 (stock contract)
        y = F.max_pool2d(r, 2, 2)
        for n in self.branch2_order:
            y = self.trunk[f"layer{n}"](y)
            feats[f"layer{n}"] = y
        head2 = self.heads[f"layer{self.spec.head2}"](y)
        out: Dict[str, Any] = {
            "head1": head1, "head2": head2, "features": feats,
            "head1_name": f"layer{self.spec.head1}",
            "head2_name": f"layer{self.spec.head2}",
        }
        if self.paf_aux is not None:
            coarse = feats[f"layer{self._coarse_paf_source().num}"]
            out["paf"] = self.paf_aux(feats["layer12"], coarse)
        return out

    # -- convenience -----------------------------------------------------
    def n_parameters(self, trainable_only: bool = True) -> int:
        ps = self.parameters()
        return sum(p.numel() for p in ps if p.requires_grad or not trainable_only)

    def exportable_parameters(self) -> int:
        n = 0
        for s in self.spec.layers:
            if s.trunk:
                m = self.trunk[f"layer{s.num}"]
                n += sum(p.numel() for p in m.parameters())
            else:
                n += sum(p.numel() for p in self.heads[f"layer{s.num}"].parameters())
        return n


# --------------------------------------------------------------------------
# BN folding
# --------------------------------------------------------------------------
@dataclass
class FoldedLayer:
    name: str
    weight: np.ndarray      # (C_out, C_in, k, k) float32
    bias: np.ndarray        # (C_out,) float32
    k: int
    stride: int
    padding: int
    c_in: int
    c_out: int
    trunk: bool


@torch.no_grad()
def fold_model(model: Z8SkeletonNet) -> Dict[str, FoldedLayer]:
    """Fold Conv2d+BN for every trunk layer and export the two 1x1 heads."""
    was_training = model.training
    model.eval()
    out: Dict[str, FoldedLayer] = {}
    for s in model.spec.layers:
        if s.trunk:
            cell = model.trunk[f"layer{s.num}"]
            conv, bn = cell.conv, cell.bn
            w = conv.weight.detach().double()
            gamma = bn.weight.detach().double()
            beta = bn.bias.detach().double()
            mean = bn.running_mean.detach().double()
            var = bn.running_var.detach().double()
            scale = gamma / torch.sqrt(var + bn.eps)
            w_fold = w * scale.view(-1, 1, 1, 1)
            if conv.bias is not None:
                b = conv.bias.detach().double()
            else:
                b = torch.zeros(s.c_out, dtype=torch.float64, device=w.device)
            b_fold = (b - mean) * scale + beta
            out[s.name] = FoldedLayer(
                name=s.name, weight=w_fold.float().cpu().numpy(),
                bias=b_fold.float().cpu().numpy(), k=s.k, stride=s.stride,
                padding=s.pad, c_in=s.c_in, c_out=s.c_out, trunk=True)
        else:
            conv = model.heads[f"layer{s.num}"]
            out[s.name] = FoldedLayer(
                name=s.name,
                weight=conv.weight.detach().float().cpu().numpy(),
                bias=(conv.bias.detach().float().cpu().numpy()
                      if conv.bias is not None else np.zeros(s.c_out, np.float32)),
                k=1, stride=1, padding=0, c_in=s.c_in, c_out=s.c_out,
                trunk=False)
    if was_training:
        model.train()
    return out


# --------------------------------------------------------------------------
# silicon layer geometry / stock scale table
# --------------------------------------------------------------------------
_PARENT_NUM = {1: None, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 9: 7,
               10: 9, 11: 10, 12: 11, 13: 12, 17: 9, 18: 17, 19: 18,
               20: 19}


def _iter_batches(batches) -> List[torch.Tensor]:
    if batches is None:
        return []
    if torch.is_tensor(batches):
        return [batches]
    if isinstance(batches, np.ndarray):
        return [torch.from_numpy(batches)]
    return list(batches)


def _to_bgr_batch(x) -> torch.Tensor:
    """Accept ``(B,3,H,W)`` / ``(3,H,W)`` / ``(H,W,3)`` and return a batch."""
    t = torch.as_tensor(x, dtype=torch.float64)
    if t.ndim == 2:
        raise ValueError("input must have a channel axis")
    if t.ndim == 3:
        if t.shape[0] == 3:
            t = t.unsqueeze(0)
        elif t.shape[-1] == 3:
            t = t.permute(2, 0, 1).unsqueeze(0)
        else:
            raise ValueError(f"cannot interpret input shape {tuple(t.shape)}")
    elif t.ndim == 4 and t.shape[-1] == 3 and t.shape[1] != 3:
        t = t.permute(0, 3, 1, 2)
    return t


@dataclass
class LayerQuant:
    """One exported layer with its exact silicon qparam record."""

    name: str
    num: int
    c_out: int
    c_in: int
    k: int
    k_store: int
    stride: int
    padding: int
    c_out_pad: int
    weight_i16: np.ndarray       # (C_out, C_in, k, k)
    weight_fp32: np.ndarray
    bias_fp32: np.ndarray
    s_acc: np.ndarray
    s_in: np.ndarray
    s_out: np.ndarray
    r_out: float
    r_in: float
    Bias: np.ndarray
    clip_min: np.ndarray
    clip_max: np.ndarray
    shift: np.ndarray
    scale: np.ndarray
    aux: np.ndarray
    a2: np.ndarray
    weight_saturations: int = 0
    bias_saturations: int = 0
    eo: bool = False

    # -- compatibility aliases -------------------------------------------
    @property
    def s_w(self):
        return self.s_acc / np.maximum(self.s_in.mean(), 1e-30)

    @property
    def s_x(self):
        return float(np.mean(self.s_in))

    @property
    def s_y(self):
        return self.s_out

    @property
    def q0(self):
        return self.Bias

    @property
    def q1(self):
        return qc.pack_clip_pair(self.clip_min, self.clip_max)

    @property
    def bias_q(self):
        return self.scale

    @property
    def aux2(self):
        return self.a2

    @property
    def m(self):
        return np.exp2(self.shift.astype(np.float64) + 14.0
                       + self.a2.astype(np.float64)) / self.scale


@torch.no_grad()
def _calibrate(model: Z8SkeletonNet, batches: Sequence[torch.Tensor],
               device: torch.device) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Return per-layer input abs-max and per-channel output abs-max."""
    xmax: Dict[str, float] = {}
    ymax: Dict[str, np.ndarray] = {}
    handles = []

    def in_hook(name):
        def hook(mod, inp, out):
            v = float(inp[0].detach().abs().max().item())
            xmax[name] = max(xmax.get(name, 0.0), v)
        return hook

    def out_hook(name):
        def hook(mod, inp, out):
            a = out.detach().abs().amax(dim=(0, 2, 3)).double().cpu().numpy()
            prev = ymax.get(name)
            ymax[name] = a if prev is None else np.maximum(prev, a)
        return hook

    for s in model.spec.layers:
        if s.trunk:
            cell = model.trunk[f"layer{s.num}"]
            handles.append(cell.conv.register_forward_hook(in_hook(s.name)))
            handles.append(cell.bn.register_forward_hook(out_hook(s.name)))
        else:
            conv = model.heads[f"layer{s.num}"]
            handles.append(conv.register_forward_hook(in_hook(s.name)))
            handles.append(conv.register_forward_hook(out_hook(s.name)))
    was_training = model.training
    model.eval()
    try:
        for b in batches:
            model(b.to(device))
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)
    return xmax, ymax


def _stock_scale_table(parsed: qc.QDataModel,
                       spec: VariantSpec) -> Dict[str, Dict[str, Any]]:
    """Extract the byte-frozen per-layer silicon scale/qparam contract."""
    out: Dict[str, Dict[str, Any]] = {}
    for s in spec.layers:
        c = parsed.conv_by_name(s.name)
        if c is None:
            raise ValueError(f"template has no conv {s.name}")
        r = parsed.weight_records[c.weight_index]
        qp = c.qparams
        out[s.name] = {
            "conv": c, "record": r,
            "s_acc": np.asarray(c.s_acc, dtype=np.float64),
            "s_out": np.asarray(c.s_out, dtype=np.float64),
            "shift": np.asarray(qp.shift, dtype=np.int64),
            "scale": np.asarray(qp.scale, dtype=np.float64),
            "a2": np.asarray(qp.a2, dtype=np.int64),
            "aux": np.asarray(qp.aux, dtype=np.int64),
            "c_out": int(r.c_out), "c_out_pad": int(r.c_out_pad),
            "c_in": int(r.c_in), "k_store": int(r.k),
        }
    # s_in[] follows the consuming layer: layer1 is the camera scale, every
    # other layer consumes its parent's s_out (layer17 consumes layer9).
    for s in spec.layers:
        info = out[s.name]
        if s.num == 1:
            info["s_in"] = np.full(s.c_in, qc.DATA_INPUT_SCALE)
            continue
        parent = _PARENT_NUM.get(s.num)
        pname = f"layer{parent}-conv" if parent is not None else None
        if pname is None or pname not in out:
            info["s_in"] = np.full(s.c_in, qc.DATA_INPUT_SCALE)
        else:
            ps = out[pname]["s_out"]
            if ps.size != s.c_in:
                raise ValueError(f"{s.name}: parent s_out {ps.size} != C_in {s.c_in}")
            info["s_in"] = ps.copy()
    return out


def _compute_equivariant_alphas(
    folded: Mapping[str, FoldedLayer],
    spec: VariantSpec,
    info: Mapping[str, Mapping[str, Any]],
    ymax: Mapping[str, np.ndarray],
    headroom: float = 0.35,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Compute per-channel equivariant scales ``(alpha_out, alpha_in)`` per layer.

    Because every trunk layer is ``Conv -> LeakyReLU(0.125)`` (and MaxPool2d is
    positively homogeneous), scaling trunk layer L's output channel ``o`` by
    ``alpha[o] > 0`` and dividing its consumer(s)' input channel ``o`` by
    ``alpha[o]`` preserves the exact FP32 head outputs while aligning every
    channel to the stock byte-frozen INT16 grid with zero clipping and zero
    weight/bias saturation.
    """
    alpha_out: Dict[str, np.ndarray] = {}
    alpha_in: Dict[str, np.ndarray] = {}

    for s in spec.layers:
        st = info[s.name]
        fl = folded[s.name]
        W = np.asarray(fl.weight, dtype=np.float64)
        b = np.asarray(fl.bias, dtype=np.float64)
        s_acc = np.asarray(st["s_acc"], dtype=np.float64)
        s_in = np.asarray(st["s_in"], dtype=np.float64)
        s_out = np.asarray(st["s_out"], dtype=np.float64)

        if s.num == 1:
            a_in = np.ones(s.c_in, dtype=np.float64)
        else:
            pnum = _PARENT_NUM.get(s.num)
            pname = f"layer{pnum}-conv"
            a_in = alpha_out[pname].copy()
        alpha_in[s.name] = a_in

        if not s.trunk:
            alpha_out[s.name] = np.ones(s.c_out, dtype=np.float64)
            continue

        y_obs = np.asarray(ymax.get(s.name, np.ones(s.c_out)), dtype=np.float64)
        y_obs = np.maximum(y_obs, 1e-6)
        # Desired output scale puts calibrated max at headroom * 32767 * s_out.
        a_out = (headroom * 32767.0 * s_out) / y_obs

        # Cap a_out so quantized weights |W_i16| <= 30000 and Bias fits int32.
        w_unit = np.abs(W) * ((s_in / a_in)[None, :, None, None] / s_acc[:, None, None, None])
        w_max = w_unit.reshape(s.c_out, -1).max(axis=1)
        w_cap = np.where(w_max > 0, 30000.0 / np.where(w_max > 0, w_max, 1.0), np.inf)
        b_abs = np.abs(b)
        b_cap = np.where(b_abs > 0, (2.0e9 * s_acc) / np.where(b_abs > 0, b_abs, 1.0), np.inf)
        a_out = np.minimum(a_out, np.minimum(w_cap, b_cap))
        a_out = np.clip(a_out, 1e-4, 1e6)
        alpha_out[s.name] = a_out

    # Ensure the feeding trunk layer before each 1x1 head leaves room so head
    # weights do not saturate int16 either (raising parent a_out lowers head W_i16).
    for hnum in (spec.head1, spec.head2):
        hs = spec.layer(hnum)
        pnum = _PARENT_NUM[hnum]
        ps = spec.layer(pnum)
        h_fl = folded[hs.name]
        h_st = info[hs.name]
        p_st = info[ps.name]
        p_fl = folded[ps.name]
        W_h = np.asarray(h_fl.weight, dtype=np.float64)
        s_acc_h = np.asarray(h_st["s_acc"], dtype=np.float64)
        s_in_h = np.asarray(h_st["s_in"], dtype=np.float64)
        a_p = alpha_out[ps.name]
        # Needed minimum a_p[i] so max_o |W_h[o,i] * s_in_h[i] / (a_p[i] * s_acc_h[o])| <= 30000
        need_num = (np.abs(W_h[:, :, 0, 0]) * (s_in_h[None, :] / s_acc_h[:, None])).max(axis=0)
        a_p_min = need_num / 30000.0
        # Only bump up where safe against parent's own weight/bias/activation ceiling
        y_obs_p = np.maximum(np.asarray(ymax.get(ps.name, np.ones(ps.c_out)), dtype=np.float64), 1e-6)
        act_cap_p = (0.85 * 32767.0 * np.asarray(p_st["s_out"], dtype=np.float64)) / y_obs_p
        a_p_in = alpha_in[ps.name]
        W_p = np.asarray(p_fl.weight, dtype=np.float64)
        s_acc_p = np.asarray(p_st["s_acc"], dtype=np.float64)
        s_in_p = np.asarray(p_st["s_in"], dtype=np.float64)
        w_unit_p = np.abs(W_p) * ((s_in_p / a_p_in)[None, :, None, None] / s_acc_p[:, None, None, None])
        w_max_p = w_unit_p.reshape(ps.c_out, -1).max(axis=1)
        w_cap_p = np.where(w_max_p > 0, 31500.0 / np.where(w_max_p > 0, w_max_p, 1.0), np.inf)
        a_p_new = np.maximum(a_p, np.minimum(a_p_min, np.minimum(act_cap_p, w_cap_p)))
        alpha_out[ps.name] = a_p_new
        alpha_in[hs.name] = a_p_new.copy()

    return {s.name: (alpha_out[s.name], alpha_in[s.name]) for s in spec.layers}


def _quantize_layer(fl: FoldedLayer, spec: LayerSpec,
                    info: Mapping[str, Any],
                    r_out_vec: Any = 1.0,
                    r_in_vec: Any = 1.0) -> LayerQuant:
    """Quantize one layer on the *stock, byte-frozen* silicon scale grid."""
    W = np.asarray(fl.weight, dtype=np.float64)
    b = np.asarray(fl.bias, dtype=np.float64)
    if W.shape != (spec.c_out, spec.c_in, spec.k, spec.k):
        raise ValueError(f"{fl.name}: folded shape {W.shape} != stock geometry")
    s_acc = np.asarray(info["s_acc"], dtype=np.float64)
    s_in = np.asarray(info["s_in"], dtype=np.float64)
    s_out = np.asarray(info["s_out"], dtype=np.float64)
    scale = np.asarray(info["scale"], dtype=np.float64)
    shift = np.asarray(info["shift"], dtype=np.int64)
    a2 = np.asarray(info["a2"], dtype=np.int64)
    clip_min, clip_max = qc.compute_safe_clips(scale, a2)
    clip_min = np.asarray(clip_min, dtype=np.int64)
    clip_max = np.asarray(clip_max, dtype=np.int64)

    ro = np.broadcast_to(np.asarray(r_out_vec, dtype=np.float64), (spec.c_out,))
    ri = np.broadcast_to(np.asarray(r_in_vec, dtype=np.float64), (spec.c_in,))

    scaled = W * ((s_in / ri)[None, :, None, None]
                  * (ro / s_acc)[:, None, None, None])
    qf = np.rint(scaled)
    n_w_sat = int(np.count_nonzero((qf > 32767) | (qf < -32767)))
    W_i16 = np.clip(qf, -32767, 32767).astype(np.int16)

    bq = np.rint(b * (ro / s_acc))
    n_b_sat = int(np.count_nonzero((bq > (1 << 31) - 1) |
                                   (bq < -(1 << 31))))
    Bias = np.clip(bq, -(1 << 31), (1 << 31) - 1).astype(np.int32)

    return LayerQuant(
        name=fl.name, num=spec.num, c_out=spec.c_out, c_in=spec.c_in,
        k=spec.k, k_store=spec.k_store, stride=spec.stride,
        padding=spec.pad, c_out_pad=_align_cout(spec),
        weight_i16=W_i16, weight_fp32=W.astype(np.float32),
        bias_fp32=b.astype(np.float32), s_acc=s_acc, s_in=s_in, s_out=s_out,
        r_out=float(np.median(ro)), r_in=float(np.median(ri)), Bias=Bias,
        clip_min=clip_min, clip_max=clip_max, shift=shift, scale=scale,
        aux=np.full(scale.size, qc.QP_AUX, dtype=np.uint8), a2=a2,
        weight_saturations=n_w_sat, bias_saturations=n_b_sat,
        eo=(spec.name in qc.EO_LAYERS and spec.c_out % 2 == 0),
    )


def _align_cout(spec: LayerSpec) -> int:
    return qc._align(spec.c_out, 4) if spec.k_store == 1 else spec.c_out


def _pack_layer_bytes(lq: LayerQuant) -> Tuple[bytes, bytes, bytes]:
    """Return the exact ``(weight, q0, q1)`` byte spans for one layer."""
    arr = lq.weight_i16
    if lq.k_store == 1:
        weight = qc.pack_1x1(arr[:, :, 0, 0], c_out_pad=lq.c_out_pad,
                             name=lq.name)
    else:
        weight = qc.pack_conv_weights(arr, lq.c_out, lq.c_in, lq.k_store,
                                      name=lq.name)
    eo = lq.eo
    cpad = lq.c_out_pad

    def lane(a, dtype):
        full = np.zeros(cpad, dtype=np.int64)
        full[:lq.c_out] = np.asarray(a)[:lq.c_out]
        if eo:
            full[:lq.c_out] = qc.apply_eo_pack(full[:lq.c_out], lq.c_out)
        return full.astype(dtype)

    q0 = lane(lq.Bias, "<i4").tobytes()
    q1 = lane(qc.pack_clip_pair(lq.clip_min, lq.clip_max), "<u4").tobytes()
    return weight, q0, q1


def _patch_blob(template_bytes: bytes, stock: qc.QDataModel,
                layers: Sequence[LayerQuant]) -> Tuple[bytes, Dict[str, int]]:
    blob = bytearray(template_bytes)
    wbase = qc.HEADER_SIZE + stock.header.meta_size
    stats = {"q0_diff": 0, "q1_diff": 0, "weight_diff": 0}
    for lq in layers:
        rec = stock.record_by_name(lq.name)
        if rec is None:
            raise ValueError(f"template has no record for {lq.name}")
        weight, q0, q1 = _pack_layer_bytes(lq)
        expect = rec.weight_bytes
        if len(weight) != expect:
            raise ValueError(f"{lq.name}: weight span {len(weight)} != {expect}")
        if len(q0) != rec.qparam1_off - rec.qparam0_off:
            raise ValueError(f"{lq.name}: q0 span mismatch")
        if len(q1) != rec.shift_off - rec.qparam1_off:
            raise ValueError(f"{lq.name}: q1 span mismatch")
        for off, buf in ((rec.weight_start, weight),
                         (rec.qparam0_off, q0),
                         (rec.qparam1_off, q1)):
            a = wbase + off
            old = bytes(blob[a:a + len(buf)])
            if old != buf:
                stats["q0_diff" if off == rec.qparam0_off else
                      ("q1_diff" if off == rec.qparam1_off else
                       "weight_diff")] += sum(
                    1 for x, y in zip(old, buf) if x != y)
            blob[a:a + len(buf)] = buf
    return bytes(blob), stats


def _block_desc_bytes(model: qc.QDataModel, start=0, end=None) -> bytes:
    chunks = []
    for t in model.tensors:
        if t.kind == "block_desc":
            if start <= t.start and (end is None or t.end <= end):
                chunks.append(model.weights_raw[t.start:t.end])
    return b"".join(chunks)


def _qparam_frozen_diff(template: bytes, blob: bytes, stock: qc.QDataModel,
                        spec: VariantSpec) -> int:
    """Bytes differing in the shift/Scale/aux/a2 lanes (must be 0)."""
    wbase = qc.HEADER_SIZE + stock.header.meta_size
    n = 0
    for s in spec.layers:
        r = stock.record_by_name(s.name)
        if r is None:
            continue
        for a, b in ((r.shift_off, r.bias_off),
                     (r.bias_off, r.aux_off),
                     (r.aux_off, r.aux2_off),
                     (r.aux2_off, r.end)):
            lo, hi = wbase + a, wbase + b
            n += sum(1 for x, y in zip(template[lo:hi], blob[lo:hi]) if x != y)
    return n


# --------------------------------------------------------------------------
# exporter
# --------------------------------------------------------------------------
def export_pytorch_to_qdata(model: Z8SkeletonNet,
                            variant: Optional[str] = None,
                            out_path: Optional[str | Path] = None,
                            template: Optional[str | Path] = None,
                            calib_batches=None,
                            device: Optional[str | torch.device] = None,
                            strict: bool = True,
                            verbose: bool = True) -> Dict[str, Any]:
    """Compile a :class:`Z8SkeletonNet` onto the byte-frozen stock template.

    ``metadata``, ``block_desc`` and the ``shift / Scale / aux / a2`` lanes are
    copied byte-for-byte from the stock blob.  Only the INT16 weights, the
    int32 ``Bias`` and the wrap-free ``(clip_min, clip_max)`` pair are written.
    """
    variant = variant or model.variant
    spec = VARIANTS[variant]
    tpl_path = Path(template) if template is not None else spec.template
    template_bytes = tpl_path.read_bytes()
    if len(template_bytes) != spec.template_size:
        raise ValueError(f"template {tpl_path} is {len(template_bytes)} B, "
                         f"expected {spec.template_size} B")
    stock = qc.parse_qdata(template_bytes)
    if stock.input_desc is None or stock.input_desc.width != 384 or \
            stock.input_desc.height != 256:
        raise ValueError("template is not a 384x256 NP2K graph")
    stock_names = [c.name for c in stock.convs]
    want = [s.name for s in spec.layers]
    if stock_names != want:
        raise ValueError(f"template conv order {stock_names} != {want}")

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(dev)
    model.eval()
    folded = fold_model(model)
    info = _stock_scale_table(stock, spec)

    batches = [b.detach().to(dev) for b in _iter_batches(calib_batches)]
    if batches:
        _, ymax = _calibrate(model, batches, dev)
    else:
        ymax = {}
        if verbose:
            print("[warn] no calibration batches: exporting the direct "
                  "stock-scale-locked quantizer")

    def make_direct():
        layers = [_quantize_layer(folded[s.name], s, info[s.name], 1.0, 1.0)
                  for s in spec.layers]
        blob, _ = _patch_blob(template_bytes, stock, layers)
        return layers, blob

    def make_equivariant(headroom: float):
        alphas = _compute_equivariant_alphas(folded, spec, info, ymax,
                                             headroom=headroom)
        layers = [_quantize_layer(folded[s.name], s, info[s.name],
                                  alphas[s.name][0], alphas[s.name][1])
                  for s in spec.layers]
        blob, _ = _patch_blob(template_bytes, stock, layers)
        return layers, blob

    # Try canonical direct R=1.0 first (exact for stock-loaded / QAT models);
    # if calibration shows saturation or parity < 0.998, run per-channel
    # equivariant rescaling across trunk layers.
    plans: List[Tuple[str, float]] = [("direct", 1.0)]
    if batches:
        plans.extend([("equiv", 0.35), ("equiv", 0.25), ("equiv", 0.50),
                      ("equiv", 0.15)])
    best = None
    attempts = []
    for mode, param in plans:
        layers, blob = (make_direct() if mode == "direct"
                        else make_equivariant(param))
        parsed = qc.parse_qdata(blob)
        pad_errors = validate_export(parsed, layers, stock, spec)
        w_sats = sum(lq.weight_saturations for lq in layers)
        b_sats = sum(lq.bias_saturations for lq in layers)
        wraps = None
        cos_min = None
        if batches:
            qout = run_qdata_int16(blob, batches[0], device=dev)
            wraps = int(qout["wraps"])
            with torch.no_grad():
                fp = model(batches[0])
            cos_vals = []
            for key, qk in (("head1", "head1_logits"),
                            ("head2", "head2_logits")):
                a = fp[key].double().flatten()
                bq = qout[qk].double().flatten()
                cos_vals.append(float(F.cosine_similarity(a, bq, dim=0)))
            cos_min = min(cos_vals)
        attempts.append({"mode": mode, "R": param, "cos_min": cos_min,
                         "wraps": wraps, "pad_errors": pad_errors,
                         "w_sats": w_sats, "b_sats": b_sats})
        good = (pad_errors == 0 and
                (wraps is None or wraps == 0) and
                (cos_min is None or cos_min > 0.998) and
                w_sats == 0 and b_sats == 0)
        if best is None or (cos_min is not None and
                            (cos_min > (best[1] or -1.0))):
            best = (param, cos_min, wraps, pad_errors, layers, blob, parsed)
        if good:
            break

    R, cos_min, wraps, pad_errors, layers, blob, parsed = best
    md_identical = parsed.meta_raw == stock.meta_raw
    block_identical = _block_desc_bytes(parsed) == _block_desc_bytes(stock)
    frozen_diff = _qparam_frozen_diff(template_bytes, blob, stock, spec)
    diffs = np.nonzero(np.frombuffer(blob, np.uint8) !=
                       np.frombuffer(template_bytes, np.uint8))[0]
    wbase = qc.HEADER_SIZE + stock.header.meta_size
    allowed = []
    for s in spec.layers:
        r = stock.record_by_name(s.name)
        allowed.extend([(r.weight_start, r.qparam0_off),
                        (r.qparam0_off, r.qparam1_off),
                        (r.qparam1_off, r.shift_off)])
    outside = 0
    for d in diffs.tolist():
        rel = d - wbase
        if not any(a <= rel < b for a, b in allowed):
            outside += 1

    report: Dict[str, Any] = {
        "variant": variant, "slot": spec.slot, "template": str(tpl_path),
        "template_size": spec.template_size, "size": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(), "n_layers": len(layers),
        "layers": layers, "conv_names": [s.name for s in spec.layers],
        "metadata_identical": bool(md_identical),
        "meta_diff": 0 if md_identical else 1,
        "tileblock_identical": outside == 0,
        "block_desc_diff": 0 if block_identical else 1,
        "sh_bi_au_a2_diff": int(frozen_diff),
        "changed_bytes": int(len(diffs)), "changed_outside_payload": outside,
        "parsed": parsed, "blob": blob, "calibrated": bool(batches),
        "pad_errors": int(pad_errors), "R": float(R), "attempts": attempts,
        "wraps": wraps if wraps is not None else -1,
        "cos_min": cos_min if cos_min is not None else -1.0,
    }
    report["structurally_valid"] = (len(parsed.convs) == spec.n_conv and
                                    md_identical and outside == 0 and
                                    block_identical and frozen_diff == 0 and
                                    pad_errors == 0 and
                                    len(blob) == spec.template_size)
    if strict and not report["structurally_valid"]:
        raise RuntimeError(f"export validation failed: {report}")
    if strict and batches and (cos_min <= 0.995 or wraps != 0):
        raise RuntimeError(f"export parity failed: R={R} cos={cos_min} "
                           f"wraps={wraps}")

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(blob)
        report["path"] = str(p)
        report["written_size"] = p.stat().st_size
    if verbose:
        print(f"[export] {variant} -> {report.get('path', '<memory>')}")
        print(f"         size={report['size']:,} B  R={R}  "
              f"sha256={report['sha256'][:16]}...")
        print(f"         meta_diff={report['meta_diff']} "
              f"block_desc_diff={report['block_desc_diff']} "
              f"sh/bi/au/a2_diff={report['sh_bi_au_a2_diff']} "
              f"pad_errors={pad_errors} wraps={wraps} "
              f"cos={cos_min}")
    return report


def validate_export(parsed: qc.QDataModel, layers: Sequence[LayerQuant],
                    stock: qc.QDataModel, spec: VariantSpec) -> int:
    """Count structural / pad / qparam violations in an exported blob."""
    errors = 0
    if len(parsed.convs) != spec.n_conv or len(parsed.weight_records) != spec.n_conv:
        errors += 1
    for lq in layers:
        s = spec.layer(lq.num)
        r = parsed.record_by_name(lq.name)
        c = parsed.conv_by_name(lq.name)
        if r is None or c is None:
            errors += 1
            continue
        sr = stock.record_by_name(lq.name)
        if (r.c_out, r.c_out_pad, r.c_in, r.k, r.weight_bytes) != \
                (sr.c_out, sr.c_out_pad, sr.c_in, sr.k, sr.weight_bytes):
            errors += 1
        if r.k == 1:
            arr = qc.unpack_1x1(r, weights=parsed.weights_raw)
            errors += int(np.count_nonzero(arr[r.c_out:]))
        elif r.k == 4:
            raw_i16 = np.frombuffer(parsed.weights_raw, dtype="<i2",
                                    count=r.weight_bytes // 2,
                                    offset=r.weight_start)
            slot = raw_i16.reshape(r.c_out_pad // 8, r.c_in, 4, 8, 4) \
                .transpose(0, 3, 1, 2, 4).reshape(r.c_out_pad, r.c_in, 4, 4)
            for idx in qc.PAD_4x4:
                errors += int(np.count_nonzero(slot[:, :, idx // 4, idx % 4]))
        # qparam lanes: logical real channels must obey the contract; every
        # stored lane past C_out must be exactly zero.
        q0, qlo, qhi, sh, bi, au, a2 = qc.read_qparam_lanes(
            parsed.weights_raw, r, logical=False)
        n = r.c_out
        errors += int(np.count_nonzero(qlo[n:]))
        errors += int(np.count_nonzero(qhi[n:]))
        errors += int(np.count_nonzero(q0[n:]))
        errors += int(np.count_nonzero(sh[n:]))
        errors += int(np.count_nonzero(bi[n:]))
        errors += int(np.count_nonzero(au[n:]))
        errors += int(np.count_nonzero(a2[n:]))
        qp = qc.logical_qparams(parsed.weights_raw, r)
        errors += int(np.count_nonzero(qp.aux.astype(np.int64) != qc.QP_AUX))
        errors += int(np.count_nonzero((qp.scale < qc.QP_SCALE_MIN) |
                                       (qp.scale > qc.QP_SCALE_MAX)))
        errors += int(np.count_nonzero((qp.a2 < qc.QP_A2_MIN) |
                                       (qp.a2 > qc.QP_A2_MAX)))
        errors += int(np.count_nonzero((qp.shift < 13) | (qp.shift > 17)))
        errors += int(np.count_nonzero(qp.clip_min > qp.clip_max))
        errors += int(np.count_nonzero(qp.clip_min < -32768))
        errors += int(np.count_nonzero(qp.clip_max > 32767))
    return errors


# --------------------------------------------------------------------------
# exact silicon INT16 forward pass from parsed binary bytes
# --------------------------------------------------------------------------
def _wrap_i16(t: torch.Tensor) -> torch.Tensor:
    return torch.remainder(t + 32768.0, 65536.0) - 32768.0


def _out_of_i16(t: torch.Tensor) -> int:
    return int(((t > 32767.0) | (t < -32768.0)).sum().item())


@torch.no_grad()
def _silicon_conv(parsed: qc.QDataModel, name: str, inp: torch.Tensor,
                  trunk: bool, device: torch.device,
                  wrap_log: Dict[str, int]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run one layer exactly as the NeuPro-S INT16 datapath does.

    Returns ``(activation_or_logits, int16_domain_activation)``.  For a trunk
    layer the first value is the int16-domain activation (natural units are
    ``y * s_out``); for a head it is the dequantized logit.
    """
    c = parsed.conv_by_name(name)
    r = parsed.weight_records[c.weight_index]
    if r.k == 1:
        W = qc.unpack_1x1(r, weights=parsed.weights_raw)[:r.c_out]
        Wt = torch.from_numpy(np.ascontiguousarray(
            W.astype(np.float64))).to(device)[:, :, None, None]
    else:
        W = qc.unpack_conv_weights(r, parsed.weights_raw)[:r.c_out]
        Wt = torch.from_numpy(np.ascontiguousarray(
            W.astype(np.float64))).to(device)
    qp = c.qparams
    Bias = torch.from_numpy(np.asarray(qp.Bias, np.float64)).to(device)
    sh = torch.from_numpy(np.asarray(qp.shift, np.float64)).to(device)
    sc = torch.from_numpy(np.asarray(qp.scale, np.float64)).to(device)
    a2 = torch.from_numpy(np.asarray(qp.a2, np.float64)).to(device)
    cmin = torch.from_numpy(np.asarray(qp.clip_min, np.float64)).to(device)
    cmax = torch.from_numpy(np.asarray(qp.clip_max, np.float64)).to(device)
    s_out = torch.from_numpy(np.asarray(c.s_out, np.float64)).to(device)

    if c.stride == 2:
        inp = F.pad(inp, (1, 1, 1, 1))
        pad = 0
    elif c.k_sem == 3:
        pad = 1
    else:
        pad = 0
    acc = F.conv2d(inp, Wt, None, stride=c.stride, padding=pad)
    s = torch.round((acc + Bias.view(1, -1, 1, 1))
                    / torch.exp2(sh.view(1, -1, 1, 1)))
    cl = torch.clamp(s, cmin.view(1, -1, 1, 1), cmax.view(1, -1, 1, 1))
    if trunk:
        pos = cl >= 0
        pos_den = torch.exp2(14.0 + a2.view(1, -1, 1, 1))
        neg_den = torch.full_like(pos_den, float(2 ** 14))
        ypos = torch.round(cl * sc.view(1, -1, 1, 1) / pos_den)
        yneg = torch.round(cl * sc.view(1, -1, 1, 1) / neg_den)
        yraw = torch.where(pos, ypos, yneg)
        nw = _out_of_i16(yraw)
        if nw:
            wrap_log[name] = wrap_log.get(name, 0) + nw
        yw = _wrap_i16(yraw)
        y = torch.where(pos, yw,
                        torch.round(yw / torch.exp2(3.0 + a2.view(1, -1, 1, 1))))
        nw2 = _out_of_i16(y)
        if nw2:
            wrap_log[name] = wrap_log.get(name, 0) + nw2
        y = _wrap_i16(y)
        return y, y
    yraw = torch.round(cl * sc.view(1, -1, 1, 1)
                       / torch.exp2(14.0 + a2.view(1, -1, 1, 1)))
    nw = _out_of_i16(yraw)
    if nw:
        wrap_log[name] = wrap_log.get(name, 0) + nw
    y = _wrap_i16(yraw)
    return y * s_out.view(1, -1, 1, 1), y


@torch.no_grad()
def run_qdata_int16(qdata_bytes_or_path, x_bgr_01,
                    device: Optional[str | torch.device] = None) -> Dict[str, Any]:
    """Run the exact silicon INT16 forward pass directly from ``.bin`` bytes.

    ``x_bgr_01`` is BGR in ``[0, 1]`` with shape ``(B,3,256,384)`` or
    ``(3,256,384)``.  Every layer is unpacked from the binary with the
    silicon-verified tilings; the six qparam lanes drive the true
    ``Bias / (clip_min, clip_max) / shift / Scale / aux=14 / a2`` op.
    """
    if isinstance(qdata_bytes_or_path, (str, Path)):
        raw = Path(qdata_bytes_or_path).read_bytes()
    else:
        raw = bytes(qdata_bytes_or_path)
    parsed = qc.parse_qdata(raw)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    x = _to_bgr_batch(x_bgr_01).to(dev)
    qx = torch.round(x / qc.DATA_INPUT_SCALE).clamp(-32768, 32767)
    wrap_log: Dict[str, int] = {}

    def run(name, inp, trunk=True):
        return _silicon_conv(parsed, name, inp, trunk, dev, wrap_log)

    z = qx
    for n in (1, 2, 3, 4, 5, 6, 7):
        if parsed.conv_by_name(f"layer{n}-conv"):
            z, _ = run(f"layer{n}-conv", z, trunk=True)
    z = F.max_pool2d(z, 2, 2)
    r, _ = run("layer9-conv", z, trunk=True)
    h = r
    for n in (10, 11, 12):
        h, _ = run(f"layer{n}-conv", h, trunk=True)
    head1, _ = run("layer13-conv", h, trunk=False)
    y = F.max_pool2d(r, 2, 2)
    has20 = parsed.conv_by_name("layer20-conv") is not None
    head2_name = "layer20-conv" if has20 else "layer19-conv"
    branch = [n for n in (17, 18, 19) if parsed.conv_by_name(f"layer{n}-conv")
              and f"layer{n}-conv" != head2_name]
    for n in branch:
        y, _ = run(f"layer{n}-conv", y, trunk=True)
    head2, _ = run(head2_name, y, trunk=False)
    return {
        "head1_logits": head1, "head2_logits": head2,
        "wraps": int(sum(wrap_log.values())), "layer_wraps": wrap_log,
        "parsed": parsed,
    }


# --------------------------------------------------------------------------
# parity
# --------------------------------------------------------------------------
@torch.no_grad()
def simulate_int16_parity(model: Z8SkeletonNet, qdata_or_report, batches,
                          device: Optional[str | torch.device] = None,
                          ) -> Dict[str, Any]:
    """Compare the FP32 model against the exact INT16 binary forward pass."""
    if isinstance(qdata_or_report, dict):
        blob = qdata_or_report.get("blob")
        if blob is None:
            raise ValueError("report has no 'blob'; pass the exported bytes")
    else:
        blob = qdata_or_report
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(dev).eval()
    results = []
    for bi, batch in enumerate(_iter_batches(batches)):
        x = batch.detach().to(dev)
        fp = model(x)
        q = run_qdata_int16(blob, x, device=dev)
        chain = {}
        for key, qk in (("head1", "head1_logits"),
                        ("head2", "head2_logits")):
            cos = float(F.cosine_similarity(
                fp[key].double().flatten(), q[qk].double().flatten(), dim=0))
            chain[key] = {"cos": cos,
                          "max_abs": float(fp[key].abs().max().item())}
        results.append({"batch": bi, "chain": chain, "wraps": q["wraps"],
                        "layer_wraps": q["layer_wraps"],
                        "cos_min": min(v["cos"] for v in chain.values()),
                        "x_shape": list(x.shape)})
    return {
        "batches": results,
        "cos_min": min((r["cos_min"] for r in results), default=0.0),
        "cos_mean": float(np.mean([r["cos_min"] for r in results]))
        if results else 0.0,
        "wrap_arounds": int(sum(r["wraps"] for r in results)),
        "n_batches": len(results),
    }


# --------------------------------------------------------------------------
# stock import / dequantization
# --------------------------------------------------------------------------
def _dequantize_parsed(parsed: qc.QDataModel, variant: str,
                       use_paf_aux: bool = False
                       ) -> Tuple[Z8SkeletonNet, Dict[str, Any]]:
    spec = VARIANTS[variant]
    model = Z8SkeletonNet(variant, use_paf_aux=use_paf_aux)
    info = _stock_scale_table(parsed, spec)
    report: Dict[str, Any] = {"layers": [], "n_layers": 0}
    for s in spec.layers:
        st = info[s.name]
        r = st["record"]
        c = st["conv"]
        if r.k == 1:
            arr = qc.unpack_1x1(r, weights=parsed.weights_raw)[:r.c_out]
            arr4 = arr[:, :, None, None]
            pad_nz = int(np.count_nonzero(
                qc.unpack_1x1(r, weights=parsed.weights_raw)[r.c_out:]))
        else:
            arr4 = qc.unpack_conv_weights(r, parsed.weights_raw)[:r.c_out]
            pad_nz = 0
        s_acc = np.asarray(c.s_acc, dtype=np.float64)
        s_in = np.asarray(st["s_in"], dtype=np.float64)
        qp = c.qparams
        w = (arr4.astype(np.float64)
             * (s_acc[:, None, None, None] / s_in[None, :, None, None]))
        b = (np.asarray(qp.Bias, dtype=np.float64) * s_acc)
        conv = model.conv_module(s.num)
        conv.weight.data.copy_(torch.from_numpy(w.astype(np.float32)))
        conv.bias.data.copy_(torch.from_numpy(b.astype(np.float32)))
        if s.trunk:
            bn = model.trunk[f"layer{s.num}"].bn
            bn.weight.data.fill_(1.0)
            bn.bias.data.zero_()
            bn.running_mean.zero_()
            bn.running_var.fill_(1.0 - bn.eps)
        report["layers"].append({
            "name": s.name, "shape": list(arr4.shape),
            "c_out_pad": r.c_out_pad, "k_store": r.k,
            "pad_ok": bool(pad_nz == 0),
            "s_acc": s_acc.tolist(), "s_in": s_in.tolist(),
            "s_out": np.asarray(c.s_out).tolist(),
        })
    report["n_layers"] = len(report["layers"])
    report["all_pad_zero"] = all(x["pad_ok"] for x in report["layers"])
    return model, report


def load_stock_into_model(variant: str, stock_path: Optional[str | Path] = None,
                          use_paf_aux: bool = False) -> Tuple[Z8SkeletonNet,
                                                              Dict[str, Any]]:
    """Faithfully dequantize a stock/optimized qdata blob into FP32.

    ``W_fp32[o,i] = W_i16[o,i] * s_acc[o] / s_in[i]`` and
    ``b_fp32[o] = Bias[o] * s_acc[o]``.  ``s_in`` is ``DATA_INPUT_SCALE`` for
    ``layer1`` and the parent's ``s_out`` afterwards (``layer17`` uses
    ``layer9``).  BN is set to the exact identity and head biases come from
    the int32 ``Bias`` lane (not from the old ``q0`` guess).
    """
    spec = VARIANTS[variant]
    path = Path(stock_path) if stock_path else spec.template
    raw = path.read_bytes()
    parsed = qc.parse_qdata(raw)
    if len(parsed.convs) != spec.n_conv:
        raise ValueError(f"{path}: {len(parsed.convs)} convs, expected {spec.n_conv}")
    model, report = _dequantize_parsed(parsed, variant, use_paf_aux)
    report["path"] = str(path)
    report["size"] = len(raw)
    return model, report


def export_qdata_to_pytorch_fp32(report_or_path, variant: Optional[str] = None
                                 ) -> Tuple[Z8SkeletonNet, Dict[str, Any]]:
    """Rebuild a faithful FP32 :class:`Z8SkeletonNet` from a qdata blob."""
    if isinstance(report_or_path, dict):
        parsed = report_or_path.get("parsed")
        if parsed is None:
            parsed = qc.parse_qdata(report_or_path["blob"])
        variant = variant or report_or_path.get("variant")
    else:
        raw = Path(report_or_path).read_bytes()
        parsed = qc.parse_qdata(raw)
        variant = variant or ("people_0x1f"
                              if parsed.conv_by_name("layer20-conv")
                              else "bird_0x20")
    model, info = _dequantize_parsed(parsed, variant, use_paf_aux=False)
    return model, info


def stock_roundtrip(variant: str, stock_path: Optional[str | Path] = None,
                    out_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Unpack+repack all stock layers and prove a byte-identical re-export."""
    spec = VARIANTS[variant]
    path = Path(stock_path) if stock_path else spec.template
    raw = path.read_bytes()
    parsed = qc.parse_qdata(raw)
    blob = bytearray(raw)
    wbase = qc.HEADER_SIZE + parsed.header.meta_size
    pad_errors = 0
    n = 0
    for c in parsed.convs:
        r = parsed.weight_records[c.weight_index]
        if r.k == 1:
            arr = qc.unpack_1x1(r, weights=parsed.weights_raw)
            pad_errors += int(np.count_nonzero(arr[r.c_out:]))
            weight = qc.pack_1x1(arr[:r.c_out], c_out_pad=r.c_out_pad,
                                 name=r.name)
        else:
            arr = qc.unpack_conv_weights(r, parsed.weights_raw)
            weight = qc.pack_conv_weights(arr[:r.c_out], r.c_out, r.c_in, r.k,
                                          name=r.name)
            if r.k == 4:
                raw_i16 = np.frombuffer(parsed.weights_raw, dtype="<i2",
                                        count=r.weight_bytes // 2,
                                        offset=r.weight_start)
                slot = raw_i16.reshape(r.c_out_pad // 8, r.c_in, 4, 8, 4) \
                    .transpose(0, 3, 1, 2, 4).reshape(r.c_out_pad, r.c_in, 4, 4)
                for idx in qc.PAD_4x4:
                    pad_errors += int(np.count_nonzero(
                        slot[:, :, idx // 4, idx % 4]))
        if len(weight) != r.weight_bytes:
            raise ValueError(f"{c.name}: repacked {len(weight)} != {r.weight_bytes}")
        a = wbase + r.weight_start
        blob[a:a + r.weight_bytes] = weight
        n += 1
    out = bytes(blob)
    reparsed = qc.parse_qdata(out)
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(out)
    return {
        "variant": variant, "path": str(path),
        "out_path": str(out_path) if out_path else None,
        "n_layers": n, "size": len(out), "expected_size": spec.template_size,
        "size_ok": len(out) == spec.template_size,
        "byte_identical": out == raw,
        "sha256": hashlib.sha256(out).hexdigest(),
        "pad_errors": pad_errors, "reparse_convs": len(reparsed.convs),
        "structurally_valid": (len(reparsed.convs) == spec.n_conv and
                               pad_errors == 0 and
                               len(out) == spec.template_size),
    }


# --------------------------------------------------------------------------
# CLI / selftest
# --------------------------------------------------------------------------
def _selftest() -> int:
    torch.manual_seed(0)
    ok = True
    for variant in VARIANTS:
        spec = VARIANTS[variant]
        print("=" * 72)
        print(describe_variant(variant))
        model = Z8SkeletonNet(variant, use_paf_aux=True).eval()
        x = torch.rand(2, 3, 256, 384)
        with torch.no_grad():
            out = model(x)
        assert out["head1"].shape == (2, spec.out_channels, 16, 24), out["head1"].shape
        assert out["head2"].shape == (2, spec.out_channels, 8, 12), out["head2"].shape
        assert len(out["paf"]) == 2
        print(f"  forward heads {tuple(out['head1'].shape)} "
              f"{tuple(out['head2'].shape)} PAF {tuple(out['paf'][0].shape)}")
        rep = export_pytorch_to_qdata(model, variant, out_path=None,
                                      calib_batches=[x], verbose=False)
        par = simulate_int16_parity(model, rep, [x])
        print(f"  export {rep['size']:,} B  md_identical={rep['metadata_identical']} "
              f"pad_errors={rep['pad_errors']}")
        print(f"  parity cos_min={par['cos_min']:.6f} "
              f"wrap_arounds={par['wrap_arounds']}")
        rt = stock_roundtrip(variant)
        print(f"  stock roundtrip: {rt['n_layers']} layers, "
              f"byte_identical={rt['byte_identical']} "
              f"size_ok={rt['size_ok']} pad_errors={rt['pad_errors']}")
        ok &= (rep["structurally_valid"] and par["cos_min"] > 0.995 and
               par["wrap_arounds"] == 0 and rt["byte_identical"])
    print("=" * 72)
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="people_0x1f")
    ap.add_argument("--out", default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--calib", type=int, default=2)
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    model = Z8SkeletonNet(args.variant, use_paf_aux=True).eval()
    x = torch.rand(max(1, args.calib), 3, 256, 384)
    rep = export_pytorch_to_qdata(model, args.variant, out_path=args.out,
                                  calib_batches=[x])
    par = simulate_int16_parity(model, rep, [x])
    print(f"parity cos_min={par['cos_min']:.6f} wraps={par['wrap_arounds']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

