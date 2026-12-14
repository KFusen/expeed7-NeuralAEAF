"""Compact, quantisation-friendly PyTorch models for Z8AI v1.

The exported integer graphs only use CONV2D / DWCONV2D / LINEAR.  Batch
normalisation is used during FP32 warm-up and folded into the preceding
convolution before QAT/export.  Hidden layers use ReLU6; the final
Global Depthwise Convolution (GDConv) uses no activation and symmetric
signed int8 fake quantisation.

GDConv is a depthwise convolution whose kernel exactly spans the final
feature map (``k_h x k_w``, stride 1, pad 0, groups == channels).  It produces
a 1x1xC map while preserving the spatial location of every response, unlike
the Wave 1 ``AdaptiveAvgPool2d(1)`` GAP which discarded 2-D position.

The three models cover the four Stage-B capabilities:

* ``BIRD_REFINE``     -> bird / non-bird veto + eye visibility + eye (x, y)
* ``LAND5``           -> five facial landmarks
* ``FACE_VIP_DUAL``   -> 128-D identity embedding + 10-D five-point refinement
"""

from __future__ import annotations

import dataclasses
import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# QAT building blocks
# ---------------------------------------------------------------------------


class ActFakeQuant(nn.Module):
    """Per-tensor unsigned 7-bit activation fake quant (0..127, zp == 0).

    The range observer is an EMA of the batch maximum.  This matches the
    integer engine's post-ReLU6 activation representation (int8, zero point
    0, clamp to 127).  The STE passes gradients through unchanged.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("running_max", torch.tensor(6.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            with torch.no_grad():
                batch_max = x.detach().amax().clamp_min(1.0e-6)
                self.running_max.mul_(0.9).add_(0.1 * batch_max)
        scale = (self.running_max.clamp_min(1.0e-6) / 127.0).to(
            device=x.device, dtype=x.dtype
        )
        quantised = torch.clamp(torch.round(x / scale), 0.0, 127.0)
        return quantised * scale + (x - x.detach())


class ActFakeQuantSigned(nn.Module):
    """Per-tensor symmetric signed int8 activation fake quant (-127..127, zp=0).

    Used by the GDConv output, which is the only hidden activation that may be
    negative.  The integer engine represents it with ``ACT_NONE`` and
    ``out_zp == 0``; the exporter uses ``max(abs(x)) / 127`` as the scale.
    The range observer is an EMA of the batch absolute maximum.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("running_absmax", torch.tensor(6.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            with torch.no_grad():
                batch_absmax = x.detach().abs().amax().clamp_min(1.0e-6)
                self.running_absmax.mul_(0.9).add_(0.1 * batch_absmax)
        scale = (self.running_absmax.clamp_min(1.0e-6) / 127.0).to(
            device=x.device, dtype=x.dtype
        )
        quantised = torch.clamp(torch.round(x / scale), -127.0, 127.0)
        return quantised * scale + (x - x.detach())


def fake_quant_weight_per_channel(weight: torch.Tensor) -> torch.Tensor:
    """Symmetric per-output-channel int8 weight fake quant with STE."""
    max_abs = (
        weight.detach()
        .abs()
        .amax(dim=tuple(range(1, weight.ndim)), keepdim=True)
        .clamp_min(1.0e-8)
    )
    scale = max_abs / 127.0
    quantised = torch.clamp(torch.round(weight / scale), -127.0, 127.0) * scale
    return weight + (quantised - weight).detach()


class ConvBNAct(nn.Module):
    """Conv2d -> BatchNorm2d -> ReLU6, with optional QAT fake quantisation."""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        k: int | tuple[int, int] = 3,
        stride: int = 1,
        pad: int | None = None,
        groups: int = 1,
        act: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(k, (tuple, list)):
            kh, kw = int(k[0]), int(k[1])
        else:
            kh = kw = int(k)
        if kh <= 0 or kw <= 0:
            raise ValueError(f"invalid kernel size {k!r}")
        if pad is None:
            # For a rectangular kernel the conservative symmetric pad is the
            # smaller half-extent.  GDConv always passes pad=0 explicitly.
            pad = min(kh, kw) // 2
        self.in_c = int(in_c)
        self.out_c = int(out_c)
        self.kh = int(kh)
        self.kw = int(kw)
        self.stride = int(stride)
        self.pad = int(pad)
        self.groups = int(groups)
        self.use_act = bool(act)
        self.is_depthwise = groups == in_c == out_c
        self.conv = nn.Conv2d(
            in_c,
            out_c,
            (self.kh, self.kw),
            stride=stride,
            padding=pad,
            groups=groups,
            bias=True,
        )
        self.bn: nn.Module = nn.BatchNorm2d(out_c)
        self.act_fq = ActFakeQuant() if self.use_act else ActFakeQuantSigned()
        self.bn_folded = False
        # Plain Python flag: deliberately not part of state_dict.
        self.qat = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv.weight
        if self.qat:
            weight = fake_quant_weight_per_channel(weight)
        y = F.conv2d(
            x,
            weight,
            self.conv.bias,
            stride=self.conv.stride,
            padding=self.conv.padding,
            groups=self.conv.groups,
        )
        y = self.bn(y)
        if self.use_act:
            y = F.relu6(y)
            if self.qat:
                y = self.act_fq(y)
        elif self.qat:
            y = self.act_fq(y)
        return y

    @torch.no_grad()
    def fold_bn(self) -> None:
        """Fold BatchNorm2d into the preceding convolution (in place)."""
        if not isinstance(self.bn, nn.BatchNorm2d):
            return
        bn = self.bn
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        self.conv.weight.mul_(scale.reshape(-1, 1, 1, 1))
        if self.conv.bias is None:
            self.conv.bias = nn.Parameter(
                (-bn.running_mean * scale + bn.bias).clone()
            )
        else:
            self.conv.bias.copy_(
                (self.conv.bias - bn.running_mean) * scale + bn.bias
            )
        self.bn = nn.Identity()
        self.bn_folded = True


# ---------------------------------------------------------------------------
# Model base / heads
# ---------------------------------------------------------------------------


class Z8Backbone(nn.Module):
    """Sequential feature extractor + spatial GDConv + optional neck + heads."""

    def __init__(
        self,
        blocks: Iterable[nn.Module],
        channels: int,
        head1_out: int,
        feat_hw: tuple[int, int],
        head2_out: int = 0,
        neck: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.blocks = nn.Sequential(*blocks)
        self.feat_h = int(feat_hw[0])
        self.feat_w = int(feat_hw[1])
        # Full-height/full-width depthwise kernel: (C, C, kh, kw) with
        # groups=C, stride=1, pad=0, no activation.  The output is 1x1xC but
        # every spatial response remains individually weighted.
        self.gdconv = ConvBNAct(
            channels,
            channels,
            k=(self.feat_h, self.feat_w),
            stride=1,
            pad=0,
            groups=channels,
            act=False,
        )
        # Optional post-GDConv 1x1 ReLU6 neck.  It exports as a standard
        # Z8AI_OP_CONV2D layer and is None for every legacy model.
        self.neck = neck
        self.head1 = nn.Linear(channels, head1_out)
        self.head2 = nn.Linear(channels, head2_out) if head2_out else None
        self.head1_out = int(head1_out)
        self.head2_out = int(head2_out)
        self.channels = int(channels)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)

    def pooled(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self.gdconv(self.features(x))
        if self.neck is not None:
            pooled = self.neck(pooled)
        return torch.flatten(pooled, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.pooled(x)
        out = self.head1(feat)
        if self.head2 is not None:
            out = torch.cat([out, self.head2(feat)], dim=1)
        return out

    def set_qat(self, enabled: bool) -> None:
        for block in self.blocks:
            block.qat = bool(enabled)
        self.gdconv.qat = bool(enabled)
        if self.neck is not None:
            self.neck.qat = bool(enabled)

    def fold_bn(self) -> None:
        for block in self.blocks:
            block.fold_bn()
        self.gdconv.fold_bn()
        if self.neck is not None:
            self.neck.fold_bn()


class BirdRefineNet(Z8Backbone):
    def __init__(self) -> None:
        super().__init__(
            [
                ConvBNAct(3, 8, 3, 2),
                ConvBNAct(8, 8, 3, 2, groups=8),
                ConvBNAct(8, 24, 1),
                ConvBNAct(24, 24, 3, 1, groups=24),
                ConvBNAct(24, 32, 1),
                ConvBNAct(32, 32, 3, 2, groups=32),
                ConvBNAct(32, 64, 1),
                ConvBNAct(64, 64, 3, 1, groups=64),
                ConvBNAct(64, 96, 1),
                ConvBNAct(96, 96, 3, 1, groups=96),
            ],
            channels=96,
            head1_out=4,
            feat_hw=(8, 12),
        )


class BirdRefineHeadZoomNet(Z8Backbone):
    """96x64 head-zoom BIRD_REFINE v2: hybrid conv stem + SimCC dual head.

    Standard 3x3 convolutions carry the early spatial/pupil detail; a 1x1
    ReLU6 neck after the spatial GDConv adds the missing nonlinearity before
    the two SimCC heads.  The exported graph still uses only CONV2D /
    DWCONV2D / LINEAR (the neck is a 1x1 CONV2D), so the C engine and Z8AI
    format are untouched.
    """

    def __init__(self) -> None:
        super().__init__(
            [
                ConvBNAct(3, 16, 3, 2),
                ConvBNAct(16, 32, 3, 2),
                ConvBNAct(32, 32, 3, 1, groups=32),
                ConvBNAct(32, 32, 1),
                ConvBNAct(32, 64, 3, 2),
                ConvBNAct(64, 64, 3, 1, groups=64),
                ConvBNAct(64, 128, 1),
                ConvBNAct(128, 128, 3, 1, groups=128),
            ],
            channels=128,
            head1_out=2,
            head2_out=80,
            feat_hw=(8, 12),
            neck=ConvBNAct(128, 128, 1, stride=1, pad=0, act=True),
        )


class BirdRefineHeadZoomSlimNet(Z8Backbone):
    """Slim 96x64 head-zoom BIRD_REFINE: ~2.52 MMACs, NEON-aligned.

    The stem is standard 3x3; all later spatial mixing is depthwise 3x3
    followed by an aligned 1x1 projection.  GDConv(8x12), the 1x1 ReLU6 neck
    and the SimCC 82-D head are unchanged from v2.1, so the integer engine,
    Z8AI format, scratch requirement and output contract remain identical.
    Every channel count is a multiple of 16.
    """

    def __init__(self) -> None:
        super().__init__(
            [
                ConvBNAct(3, 16, 3, 2),
                ConvBNAct(16, 16, 3, 2, groups=16),
                ConvBNAct(16, 32, 1),
                ConvBNAct(32, 32, 3, 1, groups=32),
                ConvBNAct(32, 48, 1),
                ConvBNAct(48, 48, 3, 2, groups=48),
                ConvBNAct(48, 64, 1),
                ConvBNAct(64, 64, 3, 1, groups=64),
                ConvBNAct(64, 80, 1),
            ],
            channels=80,
            head1_out=2,
            head2_out=80,
            feat_hw=(8, 12),
            neck=ConvBNAct(80, 80, 1, stride=1, pad=0, act=True),
        )


class Land5Net(Z8Backbone):
    def __init__(self) -> None:
        super().__init__(
            [
                ConvBNAct(3, 8, 3, 2),
                ConvBNAct(8, 8, 3, 1, groups=8),
                ConvBNAct(8, 16, 1),
                ConvBNAct(16, 16, 3, 2, groups=16),
                ConvBNAct(16, 24, 1),
                # Extra stride-2 stage lands on the required 6x6 feature map.
                ConvBNAct(24, 24, 3, 2, groups=24),
                ConvBNAct(24, 32, 1),
            ],
            channels=32,
            head1_out=10,
            feat_hw=(6, 6),
        )


class FaceVipDualNet(Z8Backbone):
    def __init__(self) -> None:
        super().__init__(
            [
                ConvBNAct(3, 16, 3, 2),
                ConvBNAct(16, 16, 3, 1, groups=16),
                ConvBNAct(16, 32, 1),
                ConvBNAct(32, 32, 3, 2, groups=32),
                # 96-wide stage keeps the MACs inside the 2.5-4.0 MMAC budget
                # while ending on the required 8x8x96 map.
                ConvBNAct(32, 96, 1),
                ConvBNAct(96, 96, 3, 2, groups=96),
                ConvBNAct(96, 96, 1),
                ConvBNAct(96, 96, 3, 1, groups=96),
            ],
            channels=96,
            head1_out=128,
            head2_out=10,
            feat_hw=(8, 8),
        )


# ---------------------------------------------------------------------------
# Specs and utilities
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    name: str
    kind: int
    in_w: int
    in_h: int
    in_c: int
    out_dim: int
    head1_dim: int
    head2_dim: int
    mac_min: float
    mac_max: float
    size_max_bytes: int
    description: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "bird": ModelSpec(
        name="bird_refine",
        kind=1,
        in_w=96,
        in_h=64,
        in_c=3,
        out_dim=4,
        head1_dim=4,
        head2_dim=0,
        mac_min=1.0e6,
        mac_max=2.0e6,
        size_max_bytes=150 * 1024,
        description="BIRD_REFINE: bird veto + eye visibility + eye (x,y)",
    ),
    "bird_headzoom": ModelSpec(
        name="bird_refine_headzoom",
        kind=1,
        in_w=96,
        in_h=64,
        in_c=3,
        out_dim=82,
        head1_dim=2,
        head2_dim=80,
        mac_min=3.0e6,
        mac_max=7.0e6,
        size_max_bytes=150 * 1024,
        description=(
            "BIRD_REFINE v2: head-zoom bird veto + eye visibility + "
            "48x32 SimCC eye logits"
        ),
    ),
    "bird_headzoom_slim": ModelSpec(
        name="bird_refine_headzoom_slim",
        kind=1,
        in_w=96,
        in_h=64,
        in_c=3,
        out_dim=82,
        head1_dim=2,
        head2_dim=80,
        mac_min=1.5e6,
        mac_max=2.6e6,
        size_max_bytes=80 * 1024,
        description=(
            "BIRD_REFINE v2.1-slim: 16-aligned depthwise/1x1 net, "
            "GDConv 8x12, 1x1 ReLU6 neck, SimCC 82-D"
        ),
    ),
    "land5": ModelSpec(
        name="land5",
        kind=2,
        in_w=48,
        in_h=48,
        in_c=3,
        out_dim=10,
        head1_dim=10,
        head2_dim=0,
        mac_min=0.3e6,
        mac_max=0.5e6,
        size_max_bytes=45 * 1024,
        description="LAND5: five facial landmarks",
    ),
    "face_vip": ModelSpec(
        name="face_vip_dual",
        kind=3,
        in_w=64,
        in_h=64,
        in_c=3,
        out_dim=138,
        head1_dim=128,
        head2_dim=10,
        mac_min=2.5e6,
        mac_max=4.0e6,
        size_max_bytes=220 * 1024,
        description="FACE_VIP_DUAL: 128-D embedding + 10-D eye refinement",
    ),
}


def build_model(name: str) -> Z8Backbone:
    key = name.lower()
    if key == "bird":
        return BirdRefineNet()
    if key == "bird_headzoom":
        return BirdRefineHeadZoomNet()
    if key == "bird_headzoom_slim":
        return BirdRefineHeadZoomSlimNet()
    if key == "land5":
        return Land5Net()
    if key == "face_vip":
        return FaceVipDualNet()
    raise ValueError(f"unknown model {name!r}")


def count_macs(model: Z8Backbone, in_w: int, in_h: int) -> int:
    h, w = in_h, in_w
    macs = 0
    for block in model.blocks:
        oh = (h + 2 * block.pad - block.kh) // block.stride + 1
        ow = (w + 2 * block.pad - block.kw) // block.stride + 1
        macs += (
            oh
            * ow
            * block.out_c
            * (block.in_c // block.groups)
            * block.kh
            * block.kw
        )
        h, w = oh, ow
    gd = model.gdconv
    gh = (h + 2 * gd.pad - gd.kh) // gd.stride + 1
    gw = (w + 2 * gd.pad - gd.kw) // gd.stride + 1
    if (gh, gw) != (1, 1):
        raise ValueError(
            f"GDConv {gd.kh}x{gd.kw} does not collapse the {h}x{w} map"
        )
    macs += gh * gw * gd.out_c * (gd.in_c // gd.groups) * gd.kh * gd.kw
    if model.neck is not None:
        neck = model.neck
        nh = (gh + 2 * neck.pad - neck.kh) // neck.stride + 1
        nw = (gw + 2 * neck.pad - neck.kw) // neck.stride + 1
        macs += (
            nh
            * nw
            * neck.out_c
            * (neck.in_c // neck.groups)
            * neck.kh
            * neck.kw
        )
    if model.head2 is not None:
        macs += model.head2.in_features * model.head2.out_features
    macs += model.head1.in_features * model.head1.out_features
    return int(macs)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


__all__ = [
    "ActFakeQuant",
    "ActFakeQuantSigned",
    "BirdRefineHeadZoomNet",
    "BirdRefineHeadZoomSlimNet",
    "BirdRefineNet",
    "ConvBNAct",
    "FaceVipDualNet",
    "Land5Net",
    "MODEL_SPECS",
    "ModelSpec",
    "Z8Backbone",
    "build_model",
    "count_macs",
    "count_params",
    "fake_quant_weight_per_channel",
]
