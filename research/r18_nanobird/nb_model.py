#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Z8-NanoBird: 64x48x3, pure DW+PW, Z8AI v1 compatible.

Operator contract (verified against z8_probe/stage_r16/src/z8ai_infer_neon.c):
  * CONV2D 3x3 stride 2 on the 3-channel RGB stem  -> dedicated stem kernel
    (in_c <= 3, out_c <= 16, out_c % 4 == 0)
  * DWCONV2D 3x3 stride 1/2                        -> dw_neon fast path
    (in_zp == 0, out_c <= 80, out_c % 8 == 0, taps <= 96)
  * CONV2D 1x1 stride 1 pad 0                      -> pw_neon fast path
    (out_c <= 80, out_c % 4 == 0)
  * GDConv (feat_h x feat_w) depthwise, ACT_NONE   -> dw_neon, taps = 48
  * 1x1 ReLU6 neck                                 -> pw_neon
  * LINEAR -> 82 Q12 logits                        -> linear_neon

No channel shuffle, no sdot, no GAP, no rectangular pointwise kernels.
Every channel count is a multiple of 8.  The largest channel count is 56,
below the kernel's Z8AI_NEON_MAX_OC = 80.
"""

from __future__ import annotations

import dataclasses

from selftrain.train.models import ConvBNAct, Z8Backbone, count_macs, count_params

IN_W = 64
IN_H = 48
IN_C = 3
# 64/2 -> 32, /2 -> 16, /2 -> 8 in width; 48/2 -> 24 -> 12 -> 6 in height.
FEAT_HW = (6, 8)
CHANNELS = 56
HEAD1_DIM = 2
HEAD2_DIM = 80          # 48 x-bins + 32 y-bins, unchanged runtime decoder
OUT_DIM = HEAD1_DIM + HEAD2_DIM


@dataclasses.dataclass(frozen=True)
class NanoBirdSpec:
    name: str = "z8_nanobird"
    kind: int = 1                    # BIRD_REFINE
    in_w: int = IN_W
    in_h: int = IN_H
    in_c: int = IN_C
    out_dim: int = OUT_DIM
    head1_dim: int = HEAD1_DIM
    head2_dim: int = HEAD2_DIM
    mac_min: float = 0.65e6
    mac_max: float = 0.90e6
    size_max_bytes: int = 25 * 1024
    description: str = (
        "Z8-NanoBird: 64x48x3 DW+PW, GDConv 8x6, 1x1 ReLU6 neck, "
        "QFL quality + 48x32 SimCC, Z8AI v1 INT8"
    )


class NanoBirdNet(Z8Backbone):
    """0.712 MMAC 64x48 net with a 56-channel 8x6 embedding."""

    def __init__(self) -> None:
        super().__init__(
            [
                ConvBNAct(3, 8, 3, 2),                 # 48x64 -> 24x32
                ConvBNAct(8, 8, 3, 2, groups=8),       # 24x32 -> 12x16
                ConvBNAct(8, 24, 1),
                ConvBNAct(24, 24, 3, 1, groups=24),
                ConvBNAct(24, 40, 1),
                ConvBNAct(40, 40, 3, 2, groups=40),    # 12x16 -> 6x8
                ConvBNAct(40, 48, 1),
                ConvBNAct(48, 48, 3, 1, groups=48),
                ConvBNAct(48, 56, 1),
            ],
            channels=CHANNELS,
            head1_out=HEAD1_DIM,
            head2_out=HEAD2_DIM,
            feat_hw=FEAT_HW,
            neck=ConvBNAct(CHANNELS, CHANNELS, 1, stride=1, pad=0, act=True),
        )


SPEC = NanoBirdSpec()


class NanoBirdFineNet(Z8Backbone):
    """Experimental stride-4 variant: 12x16 embedding, 48 channels.

    Same DW+PW operator set, but the global DWConv is 12x16 = 192 taps, which
    is above the NEON fast-path limit (96) and therefore takes the exact scalar
    fallback.  Used to test whether a finer spatial grid buys eye accuracy
    inside the same MAC/size budget.
    """

    def __init__(self) -> None:
        super().__init__(
            [
                ConvBNAct(3, 8, 3, 2),                 # 48x64 -> 24x32
                ConvBNAct(8, 8, 3, 2, groups=8),       # 24x32 -> 12x16
                ConvBNAct(8, 24, 1),
                ConvBNAct(24, 24, 3, 1, groups=24),
                ConvBNAct(24, 32, 1),
                ConvBNAct(32, 32, 3, 1, groups=32),
                ConvBNAct(32, 48, 1),
            ],
            channels=48,
            head1_out=HEAD1_DIM,
            head2_out=HEAD2_DIM,
            feat_hw=(12, 16),
            neck=ConvBNAct(48, 48, 1, stride=1, pad=0, act=True),
        )


SPEC_FINE = NanoBirdSpec(
    name="z8_nanobird_fine",
    description=(
        "Z8-NanoBird stride-4 variant: 64x48x3 DW+PW, 12x16 embedding, "
        "QFL quality + 48x32 SimCC"
    ),
)


def build_model(arch: str = "base") -> Z8Backbone:
    if arch == "base":
        return NanoBirdNet()
    if arch == "fine":
        return NanoBirdFineNet()
    raise ValueError(f"unknown arch {arch!r}")


def spec_for(arch: str = "base") -> NanoBirdSpec:
    return SPEC if arch == "base" else SPEC_FINE


def build_nanobird() -> NanoBirdNet:
    return NanoBirdNet()


def model_stats(arch: str = "base") -> dict:
    model = build_model(arch)
    return {
        "arch": arch,
        "in_w": IN_W,
        "in_h": IN_H,
        "in_c": IN_C,
        "feat_hw": [int(model.feat_h), int(model.feat_w)],
        "channels": model.channels,
        "out_dim": OUT_DIM,
        "macs": count_macs(model, IN_W, IN_H),
        "macs_m": count_macs(model, IN_W, IN_H) / 1e6,
        "params": count_params(model),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(model_stats(), indent=2))
