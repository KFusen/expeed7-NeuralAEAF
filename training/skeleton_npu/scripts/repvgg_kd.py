#!/usr/bin/env python3
"""
repvgg_kd.py -- 5-branch ACB-RepVGG, ConvNeXt-Small-FPN teacher, KD losses, EMA, INT16
range alignment, hard-negative mining and the shared teacher / student / QAT loops.

Deploy contract: ``RepZ8SkeletonNet.to_deploy_z8net()`` returns a plain
``C.p2q.Z8SkeletonNet``, so ``C.export_and_verify`` is used unmodified.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("TORCH_HOME", os.path.join(os.environ.get("Z8_TRAIN_ROOT", "."), "cache", "torch"))
sys.dont_write_bytecode = True          # keep __pycache__ out of the C: compiler dir

import copy                                                      # noqa: E402
import math                                                      # noqa: E402
import time                                                      # noqa: E402
from pathlib import Path                                         # noqa: E402
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple  # noqa: E402

import numpy as np                                               # noqa: E402
import torch                                                     # noqa: E402
import torch.nn as nn                                            # noqa: E402
import torch.nn.functional as F                                  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C                                              # noqa: E402
from train_people_skeleton_v2 import (                           # noqa: E402
    BT601_F32,
    BT601_INV_F32,
    NegImageDataset,
    _fast_to_np2k_input,
    _giou_cxcywh,
)

TARGET_KEYS = ("t1", "t2", "paf1", "paf2", "is_neg")
LossFn = Callable[..., Tuple[torch.Tensor, Dict[str, float]]]
EvalFn = Callable[[nn.Module], Dict[str, Any]]


# --------------------------------------------------------------------------
# RepVGG block
# --------------------------------------------------------------------------
class _ConvBN(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: Any, stride: int):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, stride, 0, bias=True)
        self.bn = nn.BatchNorm2d(c_out)


def _fuse_conv_bn(kernel: torch.Tensor, bias: torch.Tensor,
                  bn: nn.BatchNorm2d) -> Tuple[torch.Tensor, torch.Tensor]:
    scale = bn.weight.detach().double() / torch.sqrt(bn.running_var.double() + bn.eps)
    w = kernel.detach().double() * scale.view(-1, 1, 1, 1)
    b = (bias.detach().double() - bn.running_mean.double()) * scale + bn.bias.detach().double()
    return w, b


class RepConvBNAct(nn.Module):
    """Training-time multi-branch equivalent of ``C.p2q.ConvBNAct`` (k=3, p=1)."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1, slope: float = 0.125):
        super().__init__()
        self.c_in, self.c_out, self.stride, self.slope = c_in, c_out, stride, slope
        self.branch_3x3 = _ConvBN(c_in, c_out, 3, stride)
        # Every branch pads by (k-1)/2 per axis, so for even (H, W) and stride 1 or 2 its
        # output (y, x) is centred on input (s*y, s*x) and the kernels can be summed.
        self.branch_1x1 = _ConvBN(c_in, c_out, 1, stride)
        self.branch_3x1 = _ConvBN(c_in, c_out, (3, 1), stride)     # vertical edges
        self.branch_1x3 = _ConvBN(c_in, c_out, (1, 3), stride)     # horizontal edges
        self.branch_id = nn.BatchNorm2d(c_out) if (c_in == c_out and stride == 1) else None
        self.act = nn.LeakyReLU(slope, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.branch_3x3.bn(self.branch_3x3.conv(F.pad(x, (1, 1, 1, 1))))
        y = y + self.branch_1x1.bn(self.branch_1x1.conv(x))
        y = y + self.branch_3x1.bn(self.branch_3x1.conv(F.pad(x, (0, 0, 1, 1))))
        y = y + self.branch_1x3.bn(self.branch_1x3.conv(F.pad(x, (1, 1, 0, 0))))
        if self.branch_id is not None:
            y = y + self.branch_id(x)
        return self.act(y)

    @torch.no_grad()
    def set_aux_branch_scale(self, value: float = 0.05) -> None:
        for branch in (self.branch_1x1, self.branch_3x1, self.branch_1x3):
            branch.bn.weight.fill_(value)
        if self.branch_id is not None:
            self.branch_id.weight.fill_(value)

    @torch.no_grad()
    def fold_to_conv_bn_act(self) -> "C.p2q.ConvBNAct":
        b3 = self.branch_3x3
        w, b = _fuse_conv_bn(b3.conv.weight, b3.conv.bias, b3.bn)
        # F.pad order is (left, right, top, bottom) on the kernel
        for branch, pad in ((self.branch_1x1, (1, 1, 1, 1)),     # -> [1, 1]
                            (self.branch_3x1, (1, 1, 0, 0)),     # -> column 1
                            (self.branch_1x3, (0, 0, 1, 1))):    # -> row 1
            wk, bk = _fuse_conv_bn(branch.conv.weight, branch.conv.bias, branch.bn)
            w = w + F.pad(wk, pad)
            b = b + bk
        if self.branch_id is not None:
            ident = torch.zeros_like(w)
            idx = torch.arange(self.c_out, device=w.device)
            ident[idx, idx, 1, 1] = 1.0
            wi, bi = _fuse_conv_bn(ident, torch.zeros_like(b), self.branch_id)
            w, b = w + wi, b + bi

        cell = C.p2q.ConvBNAct(self.c_in, self.c_out, 3, self.stride, 1, slope=self.slope)
        cell.conv.weight.copy_(w.float())
        cell.conv.bias.copy_(b.float())
        cell.bn.weight.fill_(1.0)
        cell.bn.bias.zero_()
        cell.bn.running_mean.zero_()
        cell.bn.running_var.fill_(1.0 - cell.bn.eps)      # 1/sqrt(var + eps) == 1
        return cell


# --------------------------------------------------------------------------
# RepVGG student
# --------------------------------------------------------------------------
class RepZ8SkeletonNet(nn.Module):
    """``C.p2q.Z8SkeletonNet`` graph with RepVGG trunk cells and training-only extras."""

    def __init__(self, variant: str, use_paf_aux: bool = True, kd_dim: int = 256,
                 paf_hidden: int = 64):
        super().__init__()
        self.variant = variant
        self.spec = C.p2q.VARIANTS[variant]
        self.use_paf_aux = bool(use_paf_aux)
        self.kd_dim = int(kd_dim)
        h2 = self.spec.head2
        self.coarse_num = max(s.num for s in self.spec.layers if s.trunk and s.num < h2)
        self.branch2_order = [s.num for s in self.spec.layers if s.trunk and 16 < s.num < h2]

        self.trunk = nn.ModuleDict()
        self.heads = nn.ModuleDict()
        for s in self.spec.layers:
            if s.trunk:
                self.trunk[f"layer{s.num}"] = RepConvBNAct(s.c_in, s.c_out, s.stride)
            else:
                self.heads[f"layer{s.num}"] = nn.Conv2d(s.c_in, s.c_out, 1, 1, 0, bias=True)
        fine_c = self.spec.layer(12).c_out
        coarse_c = self.spec.layer(self.coarse_num).c_out
        self.paf_aux = (C.p2q.PAFAuxHead(fine_c, coarse_c, self.spec.keypoints, paf_hidden)
                        if self.use_paf_aux else None)
        for name, m in self.named_modules():
            if isinstance(m, nn.Conv2d) and "out_fine" not in name and "out_coarse" not in name:
                nn.init.kaiming_normal_(m.weight, a=0.125, mode="fan_out",
                                        nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.kd_proj1 = nn.Conv2d(fine_c, kd_dim, 1) if kd_dim > 0 else None
        self.kd_proj2 = nn.Conv2d(coarse_c, kd_dim, 1) if kd_dim > 0 else None

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        z = x
        for n in (1, 2, 3, 4, 5, 6, 7):
            z = self.trunk[f"layer{n}"](z)
        z = F.max_pool2d(z, 2, 2)
        r = self.trunk["layer9"](z)
        h = r
        for n in (10, 11, 12):
            h = self.trunk[f"layer{n}"](h)
        head1 = self.heads[f"layer{self.spec.head1}"](h)
        y = F.max_pool2d(r, 2, 2)
        for n in self.branch2_order:
            y = self.trunk[f"layer{n}"](y)
        head2 = self.heads[f"layer{self.spec.head2}"](y)
        out: Dict[str, Any] = {"head1": head1, "head2": head2, "feat1": h, "feat2": y}
        if self.paf_aux is not None:
            out["paf"] = self.paf_aux(h, y)
        if self.kd_proj1 is not None:
            out["kd_f1"] = self.kd_proj1(h)
            out["kd_f2"] = self.kd_proj2(y)
        return out

    def load_from_z8net_state(self, sd: Dict[str, torch.Tensor]) -> int:
        """Warm-start from a standard ``Z8SkeletonNet`` state dict."""
        mapped: Dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            parts = k.split(".")
            if parts[0] == "trunk" and parts[2] in ("conv", "bn"):
                mapped[".".join(parts[:2] + ["branch_3x3"] + parts[2:])] = v
            else:
                mapped[k] = v
        own = self.state_dict()
        mapped = {k: v for k, v in mapped.items() if k in own and own[k].shape == v.shape}
        n_trunk = sum(1 for k in mapped if k.endswith("branch_3x3.conv.weight"))
        if n_trunk != len(self.trunk):
            raise RuntimeError(f"warm-start matched {n_trunk}/{len(self.trunk)} trunk convs")
        self.load_state_dict(mapped, strict=False)
        for block in self.trunk.values():
            block.set_aux_branch_scale(0.05)
        return len(mapped)

    def load_from_z8net(self, ckpt_path: Path) -> int:
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        return self.load_from_z8net_state(ck["model"] if "model" in ck else ck)

    @torch.no_grad()
    def to_deploy_z8net(self, verify_tol: float = 1e-4) -> "C.p2q.Z8SkeletonNet":
        src = copy.deepcopy(self).cpu().float().eval()
        dst = C.p2q.Z8SkeletonNet(self.variant, use_paf_aux=self.use_paf_aux)
        for key, block in src.trunk.items():
            dst.trunk[key] = block.fold_to_conv_bn_act()
        dst.heads.load_state_dict(src.heads.state_dict())
        if self.use_paf_aux:
            dst.paf_aux.load_state_dict(src.paf_aux.state_dict())
        dst.eval()
        x = torch.rand(2, 3, 256, 384, generator=torch.Generator().manual_seed(1234))
        a, b = src(x), dst(x)
        diff = max(float((a[k] - b[k]).abs().max()) for k in ("head1", "head2"))
        print(f"[repvgg] fold max_abs_diff={diff:.3e} (tol={verify_tol:.1e})", flush=True)
        assert diff < verify_tol, f"RepVGG fold mismatch: {diff} >= {verify_tol}"
        return dst


# --------------------------------------------------------------------------
# teacher
# --------------------------------------------------------------------------
def _conv_bn_act(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(c_out), nn.SiLU(inplace=True))


class FPNTeacherNet(nn.Module):
    """ImageNet ConvNeXt-Small (or ResNet34) + light FPN on the student's head grids."""

    def __init__(self, variant: str, backbone: str = "convnext_small", fpn_dim: int = 256,
                 pretrained: bool = True):
        super().__init__()
        from torchvision import models as tvm
        self.variant = variant
        self.spec = C.p2q.VARIANTS[variant]
        self.fpn_dim = fpn_dim
        if backbone == "convnext_small":
            f = tvm.convnext_small(
                weights=tvm.ConvNeXt_Small_Weights.DEFAULT if pretrained else None).features
            self.stage3, self.stage4, self.stage5 = f[:4], f[4:6], f[6:]
            channels = (192, 384, 768)
        elif backbone == "resnet34":
            net = tvm.resnet34(weights=tvm.ResNet34_Weights.DEFAULT if pretrained else None)
            self.stage3 = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                                        net.layer1, net.layer2)
            self.stage4, self.stage5 = net.layer3, net.layer4
            channels = (128, 256, 512)
        else:
            raise ValueError(f"unknown teacher backbone {backbone!r}")
        self.lat3, self.lat4, self.lat5 = (nn.Conv2d(c, fpn_dim, 1) for c in channels)
        self.down3 = _conv_bn_act(fpn_dim, fpn_dim, stride=2)
        self.smooth4 = _conv_bn_act(fpn_dim, fpn_dim)
        self.smooth5 = _conv_bn_act(fpn_dim, fpn_dim)
        self.head1 = nn.Conv2d(fpn_dim, self.spec.out_channels, 1)
        self.head2 = nn.Conv2d(fpn_dim, self.spec.out_channels, 1)
        self.paf_aux = C.p2q.PAFAuxHead(fpn_dim, fpn_dim, self.spec.keypoints)
        for head in (self.head1, self.head2):
            nn.init.normal_(head.weight, 0.0, 0.01)
            nn.init.zeros_(head.bias)
            with torch.no_grad():
                for a in range(2):
                    head.bias[a * (5 + self.spec.n_classes) + 4] = -4.0
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def backbone_parameters(self) -> List[nn.Parameter]:
        return [p for m in (self.stage3, self.stage4, self.stage5) for p in m.parameters()]

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        x = (x[:, [2, 1, 0]] - self.mean) / self.std          # NP2K BGR -> ImageNet RGB
        c3 = self.stage3(x)
        c4 = self.stage4(c3)
        c5 = self.stage5(c4)
        p5 = self.smooth5(self.lat5(c5))
        p4 = self.smooth4(self.lat4(c4)
                          + F.interpolate(p5, size=c4.shape[-2:], mode="nearest")
                          + self.down3(self.lat3(c3)))
        return {"head1": self.head1(p4), "head2": self.head2(p5),
                "feat1": p4, "feat2": p5, "paf": self.paf_aux(p4, p5)}


# --------------------------------------------------------------------------
# losses
# --------------------------------------------------------------------------
def compute_loss_v3(out: Dict[str, Any], targets: Dict[str, torch.Tensor],
                    n_classes: int, spec: Any, box_cls_id: int,
                    cls_weights: Sequence[float], paf_weight: float = 0.5,
                    range_reg: float = 1e-4,
                    ) -> Tuple[torch.Tensor, Dict[str, float]]:
    """``compute_loss_v2`` generalised over class count / box class / class weights.

    Optional ``targets["ig1"/"ig2"]`` ``(B,C,H,W)`` masks mark the first ``C`` classes as
    "unlabelled here": their negative supervision (objectness, joint score, class BCE)
    is dropped.  Positives and the remaining classes stay fully supervised.
    """
    K = n_classes
    if len(cls_weights) != K:
        raise ValueError(f"need {K} class weights, got {len(cls_weights)}")
    dev = out["head1"].device
    B = out["head1"].shape[0]
    total = torch.zeros((), device=dev)
    parts: Dict[str, float] = {}
    is_neg_img = targets["is_neg"].float().view(B, 1, 1, 1)
    cls_w = torch.tensor(list(cls_weights), dtype=torch.float32, device=dev)

    for head, tkey, stride, a_off in (("head1", "t1", 16.0, 0), ("head2", "t2", 32.0, 2)):
        pred = C.split_head(out[head].float(), K)
        tgt = targets[tkey].float()
        if tgt.dim() == 4:
            tgt = tgt.view(tgt.shape[0], 2, 5 + K, tgt.shape[2], tgt.shape[3])
        obj_logit = pred[:, :, 4]
        cls_logit = pred[:, :, 5:]
        obj_t = tgt[:, :, 4]
        pos = obj_t > 0.1
        neg = ~pos
        n_pos = float(pos.sum().item())
        ig = targets.get("ig1" if head == "head1" else "ig2")
        if ig is None:
            ig = obj_t.new_zeros((B, K) + obj_t.shape[-2:])
        else:
            ig = F.pad(ig.float(), (0, 0, 0, 0, 0, K - ig.shape[1]))      # (B,K,H,W)
        ig = ig > 0.5
        obj_neg = neg & ~ig.any(dim=1, keepdim=True)                      # (B,2,H,W)

        # A. balanced focal objectness
        p_obj = torch.sigmoid(obj_logit)
        bce = F.binary_cross_entropy_with_logits(obj_logit, obj_t, reduction="none")
        pt = torch.where(pos, p_obj, 1.0 - p_obj)
        alpha = torch.where(pos, obj_logit.new_full((), 0.68), obj_logit.new_full((), 0.32))
        focal = alpha * (1.0 - pt).pow(2.0) * bce
        l_obj = ((focal * pos.float()).sum() / max(n_pos, B * 2.0)
                 + (focal * obj_neg.float() * (1.0 + is_neg_img)).sum() / max(n_pos, B * 4.0))

        # B. joint obj*cls hard-negative suppression
        p_joint = (p_obj.unsqueeze(2) * torch.sigmoid(cls_logit)).clamp(1e-6, 1.0 - 1e-6)
        mask = ((tgt[:, :, 4:5] <= 0.1) | (tgt[:, :, 5:] < 0.5)) & ~ig.unsqueeze(1)
        jn = p_joint.pow(2.0) * (-torch.log1p(-p_joint)) * mask.float()
        jn = jn * (1.0 + is_neg_img.unsqueeze(2))
        flat = jn.reshape(B, -1)
        l_ohem = flat.topk(min(16, flat.shape[1]), dim=1).values.mean()
        l_joint_all = jn.sum() / max(B * 32.0, 1.0)

        neg_cls = cls_logit.permute(0, 1, 3, 4, 2)[neg]
        neg_keep = (~ig).unsqueeze(1).expand(-1, 2, -1, -1, -1).permute(0, 1, 3, 4, 2)[neg]
        neg_cls = neg_cls[neg_keep]
        l_bg = (0.01 * F.binary_cross_entropy_with_logits(neg_cls, torch.zeros_like(neg_cls))
                if neg_cls.numel() > 0 else obj_logit.new_zeros(()))

        # C. positive class BCE + box + GIoU
        if n_pos > 0:
            idx = pos.nonzero(as_tuple=False)                 # (N,4): b,a,y,x
            pc = pred[idx[:, 0], idx[:, 1], :, idx[:, 2], idx[:, 3]]
            tc = tgt[idx[:, 0], idx[:, 1], :, idx[:, 2], idx[:, 3]]
            label_w = torch.where(tc[:, 5:] > 0.5, tc.new_full((), 2.5), tc.new_full((), 1.0))
            # e.g. a head-box positive must not teach "no eye" when the eye is unlabelled
            cls_keep = ~(ig[idx[:, 0], :, idx[:, 2], idx[:, 3]] & (tc[:, 5:] <= 0.5))
            l_cls = (F.binary_cross_entropy_with_logits(pc[:, 5:], tc[:, 5:], reduction="none")
                     * cls_w * label_w * cls_keep.float()).mean()
            l_box = (F.binary_cross_entropy_with_logits(pc[:, 0:2], tc[:, 0:2])
                     + 0.5 * F.smooth_l1_loss(pc[:, 2:4], tc[:, 2:4], beta=0.25))
            anc = torch.tensor([spec.anchors[a_off + a] for a in range(2)],
                               dtype=torch.float32, device=dev)
            aw, ah = anc[idx[:, 1], 0], anc[idx[:, 1], 1]
            gx, gy = idx[:, 3].float(), idx[:, 2].float()
            pbox = torch.stack([(gx + torch.sigmoid(pc[:, 0])) * stride,
                                (gy + torch.sigmoid(pc[:, 1])) * stride,
                                torch.exp(pc[:, 2].clamp(-4.0, 4.0)) * aw,
                                torch.exp(pc[:, 3].clamp(-4.0, 4.0)) * ah], dim=1)
            tbox = torch.stack([(gx + tc[:, 0]) * stride,
                                (gy + tc[:, 1]) * stride,
                                torch.exp(tc[:, 2].clamp(-4.0, 4.0)) * aw,
                                torch.exp(tc[:, 3].clamp(-4.0, 4.0)) * ah], dim=1)
            giou = _giou_cxcywh(pbox, tbox)
            gw = torch.where(tc[:, 5:].argmax(dim=1) == box_cls_id,
                             torch.full_like(giou, 1.5), torch.full_like(giou, 0.5))
            l_giou = (gw * (1.0 - giou)).mean()
        else:
            l_cls = l_box = l_giou = obj_logit.new_zeros(())

        l_reg = range_reg * F.relu(pred.abs() - 10.0).pow(2).mean()
        total = total + (2.0 * l_obj + 1.4 * l_cls + 2.0 * l_box + 1.5 * l_giou
                         + 1.5 * l_ohem + 0.35 * l_joint_all + l_bg + l_reg)
        for name, val in (("obj", l_obj), ("cls", l_cls), ("box", l_box),
                          ("giou", l_giou), ("ohem", l_ohem)):
            parts[f"{head}_{name}"] = float(val.detach())

    if paf_weight > 0 and "paf" in out and "paf1" in targets:
        l_paf = (F.l1_loss(out["paf"][0].float(), targets["paf1"].float()) +
                 F.l1_loss(out["paf"][1].float(), targets["paf2"].float()))
        total = total + paf_weight * l_paf
        parts["paf"] = float(l_paf.detach())
    return total, parts


def _soft_kl(s_logit: torch.Tensor, t_logit: torch.Tensor, temp: float) -> torch.Tensor:
    """Elementwise binary KL(teacher || student) at temperature ``temp``."""
    p_t = torch.sigmoid(t_logit / temp)
    return (F.binary_cross_entropy_with_logits(s_logit / temp, p_t, reduction="none")
            - F.binary_cross_entropy_with_logits(t_logit / temp, p_t, reduction="none"))


def compute_kd_loss(student_out: Dict[str, Any], teacher_out: Dict[str, Any],
                    n_classes: int, is_neg: torch.Tensor, temp: float = 2.0,
                    feat_w: float = 0.45, logit_w: float = 0.6,
                    ) -> Tuple[torch.Tensor, Dict[str, float]]:
    K = n_classes
    dev = student_out["head1"].device
    neg_img = is_neg.to(dev).float().view(-1, 1, 1, 1) > 0.5
    l_logit = torch.zeros((), device=dev)
    for head in ("head1", "head2"):
        s = C.split_head(student_out[head].float(), K)
        t = C.split_head(teacher_out[head].detach().float(), K)
        p_obj = torch.sigmoid(t[:, :, 4])

        kl = _soft_kl(s[:, :, 4], t[:, :, 4], temp)
        conf = p_obj > 0.20
        w_bg = (~conf).float() * (1.0 + 2.0 * (neg_img & (p_obj < 0.05)).float())
        l_obj = ((kl * conf.float()).sum() / conf.float().sum().clamp_min(1.0)
                 + (kl * w_bg).sum() / w_bg.sum().clamp_min(1.0))
        l_logit = l_logit + l_obj * temp * temp

        s_m, t_m = s.permute(0, 1, 3, 4, 2), t.permute(0, 1, 3, 4, 2)
        if bool(conf.any()):
            l_logit = l_logit + _soft_kl(s_m[conf][:, 5:], t_m[conf][:, 5:], temp).mean() * temp * temp
        strong = p_obj > 0.40
        if bool(strong.any()):
            sb, tb = s_m[strong][:, :4], t_m[strong][:, :4]
            l_logit = l_logit + (
                F.smooth_l1_loss(torch.sigmoid(sb[:, :2]), torch.sigmoid(tb[:, :2]))
                + F.smooth_l1_loss(sb[:, 2:], tb[:, 2:].clamp(-4.0, 4.0)))

    l_feat = torch.zeros((), device=dev)
    if "kd_f1" in student_out and feat_w > 0:
        for sk, tk in (("kd_f1", "feat1"), ("kd_f2", "feat2")):
            cos = F.cosine_similarity(student_out[sk].float(),
                                      teacher_out[tk].detach().float(), dim=1, eps=1e-6)
            l_feat = l_feat + (1.0 - cos).mean()
    total = logit_w * l_logit + feat_w * l_feat
    return total, {"kd_logit": float(l_logit.detach()), "kd_feat": float(l_feat.detach())}


# --------------------------------------------------------------------------
# EMA / preprocessing
# --------------------------------------------------------------------------
class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.step = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step += 1
        d = self.decay * (1.0 - math.exp(-self.step / 500.0))
        src = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(src[k])


def gpu_to_np2k_bgr(uint8_rgb: torch.Tensor) -> torch.Tensor:
    """``(B,3,H,W)`` uint8 RGB -> NP2K BGR [0,1] (BT.601 4:2:0) on the input device."""
    single = uint8_rgb.dim() == 3
    a = (uint8_rgb.unsqueeze(0) if single else uint8_rgb).float() / 255.0
    h, w = a.shape[-2:]
    m = torch.from_numpy(BT601_F32).to(a.device)
    inv = torch.from_numpy(BT601_INV_F32).to(a.device)
    yuv = torch.einsum("ij,bjhw->bihw", m, a)
    y, uv = yuv[:, :1], yuv[:, 1:] + 0.5
    uv = F.avg_pool2d(F.pad(uv, (0, w % 2, 0, h % 2), mode="replicate"), 2)

    def q(p: torch.Tensor, scale: float) -> torch.Tensor:
        return torch.round(16.0 + scale * p.clamp(0.0, 1.0)).clamp(0, 255)

    yf = (q(y, 219.0) - 16.0) / 219.0
    uvf = (q(uv, 224.0) - 16.0) / 224.0 - 0.5
    uvf = uvf.repeat_interleave(2, 2).repeat_interleave(2, 3)[..., :h, :w]
    rgb = torch.einsum("ij,bjhw->bihw", inv, torch.cat([yf, uvf], dim=1))
    out = rgb[:, [2, 1, 0]].clamp(0.0, 1.0)
    return out[0] if single else out


# --------------------------------------------------------------------------
# INT16 range alignment / hard-negative mining
# --------------------------------------------------------------------------
@torch.no_grad()
def align_int16_dynamic_range(deploy_model: "C.p2q.Z8SkeletonNet", calib_loader,
                              device: torch.device, n_batches: int = 16,
                              headroom: float = 0.35) -> Dict[str, Tuple[float, float]]:
    """Bounded per-channel equivariant rescaling towards the stock ``s_out`` grid.

    Exact because trunk cells are Conv -> (identity BN) -> LeakyReLU: scaling an
    output channel by ``alpha`` and dividing every consumer's input channel by it
    leaves the heads unchanged.  layer7 is left alone; layer9 compensates both
    layer10 and layer17.  Leaves the model on CPU in eval mode.
    """
    spec = deploy_model.spec
    parsed = C.qc.parse_qdata(spec.template.read_bytes())            # read-only
    records = {s.num: parsed.conv_by_name(s.name) for s in spec.layers}
    parents = C.p2q._PARENT_NUM
    nums = [s.num for s in spec.layers if s.trunk and s.num != 7]
    peaks: Dict[int, torch.Tensor] = {}

    def hook(num: int):
        def fn(_module, _inp, out):
            a = out.detach().float().clamp_min(0).transpose(0, 1).flatten(1)
            q = a.kthvalue(max(1, int(math.ceil(0.999 * a.shape[1]))), dim=1).values.cpu()
            peaks[num] = torch.maximum(peaks[num], q) if num in peaks else q
        return fn

    deploy_model.to(device).eval()
    handles = [deploy_model.trunk[f"layer{n}"].register_forward_hook(hook(n)) for n in nums]
    try:
        for i, batch in enumerate(calib_loader):
            if i >= n_batches:
                break
            deploy_model(batch["image"].to(device))
    finally:
        for h in handles:
            h.remove()

    deploy_model.to("cpu")
    x = torch.rand(2, 3, 256, 384, generator=torch.Generator().manual_seed(4321))
    before = deploy_model(x)

    def scale_of(values: Any, n: int) -> torch.Tensor:
        return torch.from_numpy(np.array(values, dtype=np.float64)[:n])

    stats: Dict[str, Tuple[float, float]] = {}
    for num in nums:                                  # ascending = parents first
        s = spec.layer(num)
        conv = deploy_model.conv_module(num)
        s_out = scale_of(records[num].s_out, s.c_out)
        s_in = (scale_of(records[parents[num]].s_out, s.c_in) if parents[num] is not None
                else torch.full((s.c_in,), float(C.qc.DATA_INPUT_SCALE), dtype=torch.float64))
        peak = peaks[num].double()
        alpha = torch.where(peak > 1e-6, headroom * 32767.0 * s_out / peak.clamp_min(1e-6),
                            torch.ones_like(peak))
        # keep this layer's and its consumers' weights inside INT16 on the stock grid
        s_acc = scale_of(records[num].s_acc, s.c_out)
        own = (conv.weight.double().abs() * s_in.view(1, -1, 1, 1)
               / s_acc.view(-1, 1, 1, 1)).flatten(1).amax(1)
        alpha = torch.minimum(alpha, 30000.0 / own.clamp_min(1e-12))
        consumers = [m for m in spec.layers if parents.get(m.num) == num]
        for m in consumers:
            w = deploy_model.conv_module(m.num).weight.double().abs()
            acc_m = scale_of(records[m.num].s_acc, m.c_out)
            need = (w * s_out.view(1, -1, 1, 1) / acc_m.view(-1, 1, 1, 1)).amax(dim=(0, 2, 3))
            alpha = torch.maximum(alpha, need / 30000.0)
        alpha = alpha.clamp(0.5, 2.0).float()

        conv.weight.mul_(alpha.view(-1, 1, 1, 1))
        conv.bias.mul_(alpha)
        inputs = [deploy_model.conv_module(m.num) for m in consumers]
        if deploy_model.paf_aux is not None:          # PAF aux also reads layer12 / coarse
            if num == 12:
                inputs.append(deploy_model.paf_aux.fine[0])
            if num == deploy_model._coarse_paf_source().num:
                inputs.append(deploy_model.paf_aux.coarse[0])
        for mod in inputs:
            mod.weight.div_(alpha.view(1, -1, 1, 1))
        stats[f"layer{num}"] = (round(float(alpha.min()), 3), round(float(alpha.max()), 3))

    after = deploy_model(x)
    diff = max(float((before[k] - after[k]).abs().max()) for k in ("head1", "head2"))
    print(f"[align] max_abs_diff={diff:.3e} alpha(min,max)={stats}", flush=True)
    assert diff < 1e-4, f"equivariant rescaling changed the outputs: {diff}"
    return stats


@torch.no_grad()
def mine_hard_negatives(model: nn.Module, paths: Sequence[Path], device: torch.device, *,
                        max_scan: int = 6000, top_k: int = 1000, batch_size: int = 64,
                        num_workers: int = 0, seed: int = 0,
                        ) -> Tuple[List[Path], Dict[str, float]]:
    """Rank negatives by peak decoded ``obj*cls`` score; return the hardest ``top_k``."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(paths), size=min(max_scan, len(paths)), replace=False)
    scan = [paths[int(i)] for i in pick]
    loader = C.make_loader(NegImageDataset(scan), batch_size=batch_size, shuffle=False,
                           num_workers=num_workers)
    model.eval()
    K = model.spec.n_classes
    scores: List[float] = []
    for batch in loader:
        out = model(batch["image"].to(device, non_blocking=True))
        peak = None
        for head in ("head1", "head2"):
            p = C.split_head(out[head].float(), K)
            joint = (torch.sigmoid(p[:, :, 4:5]) * torch.sigmoid(p[:, :, 5:])).flatten(1).amax(1)
            peak = joint if peak is None else torch.maximum(peak, joint)
        scores += peak.cpu().tolist()
    arr = np.asarray(scores)
    order = np.argsort(-arr)[:top_k]
    quantiles = {f"q{q}": round(float(np.quantile(arr, q / 100)), 4) for q in (50, 90, 99, 100)}
    print(f"[mine] scanned={len(scan)} kept={len(order)} quantiles={quantiles}", flush=True)
    return [scan[int(i)] for i in order], quantiles


def parse_epochs(text: str) -> List[int]:
    return sorted({int(t) for t in str(text).split(",") if t.strip()})


# --------------------------------------------------------------------------
# data loading (epoch travels with each index, so persistent workers see it)
# --------------------------------------------------------------------------
class EpochSampler(torch.utils.data.Sampler):
    def __init__(self, n: int, num_samples: int = 0, seed: int = 0):
        self.n = n
        self.num_samples = num_samples if 0 < num_samples < n else n
        self.seed = seed
        self.epoch = 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 100003 + self.epoch)
        for i in torch.randperm(self.n, generator=g)[: self.num_samples].tolist():
            yield (self.epoch, i)

    def __len__(self) -> int:
        return self.num_samples


def make_epoch_loader(ds, batch_size: int, num_workers: int, drop_last: bool,
                      epoch_samples: int = 0, seed: int = 0):
    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, sampler=EpochSampler(len(ds), epoch_samples, seed),
        num_workers=int(num_workers), drop_last=drop_last,
        pin_memory=torch.cuda.is_available(), persistent_workers=(num_workers > 0))


# --------------------------------------------------------------------------
# training loops
# --------------------------------------------------------------------------
def run_epoch(model: nn.Module, loader, opt, device: torch.device, loss_fn: LossFn,
              use_amp: bool, max_steps: Optional[int] = None,
              teacher: Optional[nn.Module] = None,
              kd_cfg: Optional[Dict[str, float]] = None,
              ema: Optional[ModelEMA] = None, freeze_bn: bool = False,
              ) -> Tuple[float, Dict[str, float]]:
    model.train()
    if freeze_bn:
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
    amp_on = use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_on and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_on and amp_dtype == torch.float16))
    params = [p for p in model.parameters() if p.requires_grad]
    total, steps, parts = 0.0, 0, {}
    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        tgts = {k: batch[k].to(device, non_blocking=True)
                for k in TARGET_KEYS + ("ig1", "ig2") if k in batch}
        opt.zero_grad(set_to_none=True)
        t_out = None
        with torch.amp.autocast("cuda", enabled=amp_on, dtype=amp_dtype):
            out = model(imgs)
            if teacher is not None:
                with torch.no_grad():
                    t_out = teacher(imgs)
        loss, parts = loss_fn(out, tgts)
        if t_out is not None:
            kd, kd_parts = compute_kd_loss(out, t_out, model.spec.n_classes,
                                           tgts["is_neg"], **(kd_cfg or {}))
            loss = loss + kd
            parts.update(kd_parts)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss: {parts}")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        scaler.step(opt)
        scaler.update()
        if ema is not None:
            ema.update(model)
        total += float(loss.detach())
        steps += 1
        if max_steps is not None and steps >= max_steps:
            break
    if steps == 0:
        raise RuntimeError("empty training loader")
    return total / steps, parts


def _warm_cosine(epoch: int, epochs: int, warmup: int, floor: float = 0.02) -> float:
    if epoch <= warmup:
        return epoch / max(warmup, 1)
    t = (epoch - warmup) / max(epochs - warmup, 1)
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))


def _log(tag: str, ep: int, epochs: int, loss: float, parts: Dict[str, float], t0: float) -> None:
    keys = ("head1_obj", "head1_cls", "head1_box", "head1_giou", "kd_logit", "kd_feat")
    info = " ".join(f"{k}={parts[k]:.4f}" for k in keys if k in parts)
    print(f"  [{tag} ep {ep:02d}/{epochs}] loss={loss:.4f} {info} ({time.time()-t0:.1f}s)", flush=True)


def _log_val(tag: str, metrics: Dict[str, Any]) -> None:
    flat = {k: v for k, v in metrics.items() if not isinstance(v, dict)}
    print(f"    [val-{tag}] {flat}", flush=True)


def save_ckpt(payload: Dict[str, Any], path: Path) -> None:
    """Atomic save, so an interruption cannot leave a truncated checkpoint."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_model_ckpt(model: nn.Module, path: Path) -> Dict[str, Any]:
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    return ck


def train_teacher(teacher: FPNTeacherNet, loader, loss_fn: LossFn, eval_fn: EvalFn,
                  device: torch.device, *, epochs: int, lr: float, use_amp: bool,
                  best_path: Path, eval_every: int = 2, max_steps: Optional[int] = None,
                  auto_resume: bool = False) -> FPNTeacherNet:
    """Train the teacher and return it (best weights, frozen, eval mode).

    With ``auto_resume`` a finished run is reused and an interrupted one continues
    from ``<best>_last.pt``.
    """
    last_path = best_path.with_name(best_path.stem + "_last.pt")
    teacher.to(device)
    backbone_ids = {id(p) for p in teacher.backbone_parameters()}
    groups = [
        {"params": [p for p in teacher.parameters() if id(p) in backbone_ids], "base": lr * 0.25},
        {"params": [p for p in teacher.parameters() if id(p) not in backbone_ids], "base": lr},
    ]
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=1e-4)
    start, best, done = 1, -1e9, False
    if auto_resume and last_path.exists():
        ck = load_model_ckpt(teacher, last_path)
        opt.load_state_dict(ck["opt"])
        start, best = ck["epoch"] + 1, ck["best"]
        done = ck["epoch"] >= epochs
        print(f"[teacher] resume {last_path} at epoch {ck['epoch']}/{epochs}", flush=True)
    elif auto_resume and best_path.exists():
        done = True
    if not done:
        for ep in range(start, epochs + 1):
            f = _warm_cosine(ep, epochs, 1)
            for g in opt.param_groups:
                g["lr"] = g["base"] * f
            loader.sampler.set_epoch(ep)
            t0 = time.time()
            loss, parts = run_epoch(teacher, loader, opt, device, loss_fn, use_amp, max_steps)
            _log("teacher", ep, epochs, loss, parts, t0)
            if ep % eval_every == 0 or ep == epochs:
                vm = eval_fn(teacher)
                _log_val("teacher", vm)
                if vm["score"] >= best:
                    best = vm["score"]
                    save_ckpt({"model": teacher.state_dict(), "epoch": ep, "metrics": vm}, best_path)
            save_ckpt({"model": teacher.state_dict(), "opt": opt.state_dict(),
                       "epoch": ep, "best": best}, last_path)
    load_model_ckpt(teacher, best_path)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(f"[teacher] ready: {best_path}", flush=True)
    return teacher


def train_student(student: RepZ8SkeletonNet, teacher: nn.Module, loader, loss_fn: LossFn,
                  eval_fn: EvalFn, device: torch.device, *, epochs: int, lr: float,
                  use_amp: bool, best_path: Path, eval_every: int = 2,
                  max_steps: Optional[int] = None, warmup: int = 3,
                  after_epoch: Optional[Callable[[int, ModelEMA], Any]] = None,
                  last_path: Optional[Path] = None, resume_path: Optional[Path] = None,
                  hnm_ds: Any = None, save_every: int = 5) -> Any:
    """RepVGG + KD + EMA.  Saves the best EMA weights; returns the last loader used.

    ``last_path`` receives the full training state; ``resume_path`` restores it
    (model, EMA, optimizer, epoch, best score, mined negatives).  The LR schedule
    is a function of the epoch, so it needs no separate state.
    """
    student.to(device)
    ema = ModelEMA(student)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    best, start = -1e9, 1
    kd_cfg = {"logit_w": 0.65, "feat_w": 0.45}
    if resume_path is not None:
        ck = load_model_ckpt(student, resume_path)
        ema.module.load_state_dict(ck["ema"])
        ema.step = ck["ema_step"]
        opt.load_state_dict(ck["opt"])
        best, start = ck["best"], ck["epoch"] + 1
        if hnm_ds is not None and ck["hard_negs"]:
            # must happen before the first iteration spawns the loader workers
            hnm_ds.add_hard_negatives([Path(p) for p in ck["hard_negs"]], weight=4)
        print(f"[student] resume {resume_path}: next epoch {start}/{epochs}, "
              f"hard_negs={len(ck['hard_negs'])}", flush=True)
    for ep in range(start, epochs + 1):
        for g in opt.param_groups:
            g["lr"] = lr * _warm_cosine(ep, epochs, warmup)
        loader.sampler.set_epoch(ep)
        t0 = time.time()
        loss, parts = run_epoch(student, loader, opt, device, loss_fn, use_amp, max_steps,
                                teacher=teacher, kd_cfg=kd_cfg, ema=ema)
        _log("student", ep, epochs, loss, parts, t0)
        if ep % eval_every == 0 or ep == epochs:
            vm = eval_fn(ema.module)
            _log_val("ema", vm)
            if vm["score"] >= best:
                best = vm["score"]
                save_ckpt({"model": ema.module.state_dict(), "variant": student.variant,
                           "epoch": ep, "metrics": vm}, best_path)
                print(f"    [save] best EMA -> {best_path} (score={best:.4f})", flush=True)
        new_loader = after_epoch(ep, ema) if after_epoch is not None else None
        if new_loader is not None:
            loader = new_loader
        if last_path is not None and (ep % save_every == 0 or ep == epochs
                                      or new_loader is not None):
            save_ckpt({"model": student.state_dict(), "ema": ema.module.state_dict(),
                       "ema_step": ema.step, "opt": opt.state_dict(), "epoch": ep, "best": best,
                       "hard_negs": sorted(str(p) for p in getattr(hnm_ds, "hard_negs", ()))},
                      last_path)
    return loader


def train_qat(model: nn.Module, teacher: nn.Module, loader, loss_fn: LossFn, eval_fn: EvalFn,
              device: torch.device, *, epochs: int, lr: float, best_path: Path,
              epoch_offset: int, max_steps: Optional[int] = None) -> Dict[str, Any]:
    """INT16 QAT on the folded net.  Leaves the best weights loaded in ``model``.

    BatchNorm is frozen: folded BNs are identities, so batch statistics would
    destroy the fused weights' behaviour.
    """
    n_conv = C.convert_to_qat(model)
    model.to(device)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    best, best_metrics = -1e9, {}
    print(f"[qat] {n_conv} convs, {epochs} epochs, lr={lr:.2e}", flush=True)
    for ep in range(1, epochs + 1):
        loader.sampler.set_epoch(epoch_offset + ep)
        t0 = time.time()
        loss, parts = run_epoch(model, loader, opt, device, loss_fn, False, max_steps,
                                teacher=teacher, kd_cfg={"logit_w": 0.35, "feat_w": 0.0},
                                freeze_bn=True)
        sched.step()
        _log("qat", ep, epochs, loss, parts, t0)
        vm = eval_fn(model)
        _log_val("qat", vm)
        if vm["score"] >= best:
            best, best_metrics = vm["score"], vm
            save_ckpt({"model": model.state_dict(), "variant": model.variant,
                       "epoch": ep, "metrics": vm}, best_path)
    load_model_ckpt(model, best_path)
    model.eval()
    return best_metrics
