#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Differentiable PyTorch mirror of the EXPEED 7 pcnnp_744 physical stream.

The command stream is a fixed sequence of 16x16 f16 matrix ops, max-pools and
bank copies.  For training we replay the stream with a *tile canvas* instead of
the hardware's mutable 2x16x256x256 bank, so autograd never sees an in-place
overwrite of a tensor that was saved for backward.  Each matrix group becomes a
3x3 (or 1x1) conv2d whose kernel is assembled from the 2941 matrix parameters.

Weight QAT is a straight-through f16 quantiser.  Bank/activation writes can
also be f16-quantised with STE for hardware-faithful forward noise.

The grouped-conv replay is numerically close to, but not bit-identical with,
``repos/e7-bird-network/core.py`` at tile borders (the hardware applies a
per-matrix validity mask).  Exact evaluation always uses the published CUDA
physical stream / CPU core; this module is only for gradients.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.dont_write_bytecode = True

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import r20_common as C  # noqa: E402


def half_ste(x: torch.Tensor) -> torch.Tensor:
    return x + (x.to(torch.float16).to(torch.float32) - x).detach()


class BankCanvas:
    """Append-only tile canvas replicating bank write order.

    A coarse spatial index keeps reads near O(intersecting tiles) instead of
    O(all tiles), which matters: the stream writes hundreds of tiles.
    """

    __slots__ = ("tiles", "index", "block")

    def __init__(self, block: int = 64):
        self.tiles = []
        self.index = {}
        self.block = block

    def write(self, oy, ox, data):
        ti = len(self.tiles)
        self.tiles.append((int(oy), int(ox), data))
        th, tw = data.shape[2], data.shape[3]
        b = self.block
        by0, by1 = oy // b, (oy + th - 1) // b
        bx0, bx1 = ox // b, (ox + tw - 1) // b
        for by in range(by0, by1 + 1):
            for bx in range(bx0, bx1 + 1):
                self.index.setdefault((by, bx), []).append(ti)

    def read(self, y0, x0, hy, wx):
        first = self.tiles[0][2]
        out = torch.zeros(first.shape[0], 16, hy, wx,
                          dtype=first.dtype, device=first.device)
        y1, x1 = y0 + hy, x0 + wx
        b = self.block
        cand = set()
        for by in range(y0 // b, (y1 - 1) // b + 1):
            for bx in range(x0 // b, (x1 - 1) // b + 1):
                cand.update(self.index.get((by, bx), ()))
        for ti in sorted(cand):
            ty, tx, data = self.tiles[ti]
            th, tw = data.shape[2], data.shape[3]
            iy0, iy1 = max(y0, ty), min(y1, ty + th)
            ix0, ix1 = max(x0, tx), min(x1, tx + tw)
            if iy1 <= iy0 or ix1 <= ix0:
                continue
            out[:, :, iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = \
                data[:, :, iy0 - ty:iy1 - ty, ix0 - tx:ix1 - tx]
        return out


def group3x3(rel):
    """Cluster relative read offsets into 3x3 conv groups (or 1x1)."""
    rel = list(rel)
    remaining = set(range(len(rel)))
    groups = []
    while remaining:
        i = min(remaining)
        y, x = rel[i]
        if all((y + dy, x + dx) in rel for dy in range(3) for dx in range(3)) and \
           len([1 for (yy, xx) in rel if y <= yy <= y + 2 and x <= xx <= x + 2]) == 9:
            mapping = []
            for dy in range(3):
                for dx in range(3):
                    j = rel.index((y + dy, x + dx))
                    mapping.append((j, dy, dx))
                    remaining.discard(j)
            groups.append((y, x, 3, mapping))
        else:
            j = rel.index((y, x))
            groups.append((y, x, 1, [(j, 0, 0)]))
            remaining.discard(j)
    return groups


def _merge_ops(ops):
    """Merge consecutive same-geometry input/copy ops into one 16-lane op."""
    out = []
    i = 0
    n = len(ops)
    while i < n:
        o = ops[i]
        tag = o["tag"]
        if tag == "matrix":
            j = i
            ms = []
            while j < n and ops[j]["tag"] == "matrix":
                ms.append(ops[j])
                j += 1
                if ms[-1]["final"]:
                    break
            if not ms[-1]["final"]:
                raise RuntimeError(f"matrix group at {i} has no final flag")
            out.append({"tag": "batch", "mats": ms})
            i = j
            continue
        if tag in ("input", "b2w", "b2h", "w2b"):
            j = i + 1
            lanes = [o["lane"]]
            while j < n and ops[j]["tag"] == tag:
                p, q = ops[j], o
                if tag in ("input", "w2b"):
                    same = (p["sy"], p["sx"], p["h"], p["w"]) == (q["sy"], q["sx"], q["h"], q["w"])
                elif tag == "b2w":
                    same = (p["bank"], p["sy"], p["sx"], p["h"], p["w"]) == (q["bank"], q["sy"], q["sx"], q["h"], q["w"])
                else:
                    same = (p["bank"], p["sy"], p["sx"], p["h"], p["w"]) == (q["bank"], q["sy"], q["sx"], q["h"], q["w"])
                if not same:
                    break
                lanes.append(p["lane"])
                j += 1
            if len(lanes) >= 1:
                merged = dict(o)
                merged["lanes"] = lanes
                merged["lane_order"] = [int(x) for x in lanes]
                merged["idx_stack"] = np.stack([x["index"] for x in ops[i:j]])
                merged["lane_ops"] = ops[i:j]
                out.append(merged)
                i = j
                continue
        out.append(o)
        i += 1
    return out


class PhysicalMirror(nn.Module):
    def __init__(self, body: bytes | None = None, device="cpu"):
        super().__init__()
        self.device = torch.device(device)
        if body is None:
            body, _ = C.load_container_body(C.V2_BIN, 0x40)
        self.template = bytes(body)
        self.body_len = len(body)
        data = C.load_commands()
        self.ops = C.compile_ops(data["events"], body)
        self.ops_merged = _merge_ops(self.ops)
        mats = C.matrix_records(self.ops)
        self.mats = mats
        w = np.stack([np.frombuffer(body, "<f2", 256, o["weight_off"])
                      .astype(np.float32).reshape(16, 16) for o in mats])
        b = np.zeros((114, 16), np.float32)
        for o in mats:
            if o["bias_off"] is not None:
                b[o["batch"]] = np.frombuffer(body, "<f2", 16, o["bias_off"]).astype(np.float32)
        self.weight = nn.Parameter(torch.from_numpy(w).to(self.device))
        self.bias = nn.Parameter(torch.from_numpy(b).to(self.device))
        self.acts = {int(k): v for k, v in data["activations"].items()}
        self.n_batches = 114
        # per-batch matrix index list + group plan
        self.batch_idx = []
        cur = []
        for i, o in enumerate(mats):
            cur.append(i)
            if o["final"]:
                self.batch_idx.append(cur)
                cur = []
        self.plans = []
        # map each matrix to its (batch, position in batch)
        for bi, idxs in enumerate(self.batch_idx):
            ms = [mats[i] for i in idxs]
            m0 = ms[0]
            rel = [(o["sy"] - m0["sy"], o["sx"] - m0["sx"]) for o in ms]
            groups = group3x3(rel)
            plan = {
                "m0": m0, "idxs": idxs, "groups": groups,
                "act": torch.tensor(
                    [0.125 if (k[0] == 2) else 1.0 for k in self.acts[bi]],
                    dtype=torch.float32, device=self.device),
                "has_act": any(k[0] != 0 for k in self.acts[bi]),
            }
            # order of matrix indices in kernel order per group
            plan["order"] = [mapping for (_, _, _, mapping) in groups]
            self.plans.append(plan)
        self._merged = self.ops_merged

    # ------------------------------------------------------------------
    def quant_weight(self):
        return half_ste(self.weight)

    def _conv_batch(self, plan, banks, qat, batch=None):
        m0 = plan["m0"]
        h, w, s = m0["h"], m0["w"], m0["stride"]
        src, dst = m0["src"], m0["dst"]
        wq = self.quant_weight()
        win_list, wt_list = [], []
        for (gy, gx, ksize, mapping) in plan["groups"]:
            if ksize == 3:
                hy = (h - 1) * s + 3
                wx = (w - 1) * s + 3
            else:
                hy = (h - 1) * s + 1
                wx = (w - 1) * s + 1
            win_list.append(banks[src].read(m0["sy"] + gy, m0["sx"] + gx, hy, wx))
            order = sorted(mapping, key=lambda z: (z[1], z[2]))
            ids = [plan["idxs"][j] for (j, _, _) in order]
            ws = torch.stack([wq[i] for i in ids], dim=0)
            if ksize == 3:
                wt = ws.reshape(3, 3, 16, 16).permute(2, 3, 0, 1).contiguous()
            else:
                wt = ws.reshape(16, 16, 1, 1)
            wt_list.append(wt)
        xin = torch.cat(win_list, dim=1)
        wt = torch.cat(wt_list, dim=1)
        out = F.conv2d(xin, wt, None, stride=s)
        bias = half_ste(self.bias[plan["m0"]["batch"]])
        out = out + bias[None, :, None, None]
        if plan["has_act"]:
            out = torch.where(out < 0, out * plan["act"][None, :, None, None], out)
        if qat:
            out = half_ste(out)
        return out

    # ------------------------------------------------------------------
    def forward(self, pixels, qat=True, return_banks=False):
        """pixels: (B,3,256,384) float32 in [0,1)."""
        if pixels.ndim != 4 or tuple(pixels.shape[1:]) != (3, 256, 384):
            raise ValueError(tuple(pixels.shape))
        n = pixels.shape[0]
        dev = pixels.device
        input_flat = pixels.reshape(n, -1)
        input_flat = input_flat.to(torch.float16).to(torch.float32)
        banks = [BankCanvas(), BankCanvas()]
        head = torch.zeros(n, 25344 // 2, device=dev)
        work = torch.zeros(n, 1048576 // 2, device=dev)
        bi = 0
        for o in self._merged:
            tag = o["tag"]
            if tag == "batch":
                out = self._conv_batch(self.plans[bi], banks, qat)
                m0 = self.plans[bi]["m0"]
                banks[1 - m0["src"]].write(m0["oy"], m0["ox"], out)
                bi += 1
            elif tag == "input":
                h, w = o["h"], o["w"]
                tile = torch.zeros(n, 16, h, w, device=dev)
                tile[:, o["lane_order"]] = input_flat[:, torch.as_tensor(
                    o["idx_stack"], device=dev)]
                banks[0].write(o["sy"], o["sx"], tile)
            elif tag == "pool":
                z = banks[o["bank"]].read(o["sy"], o["sx"], o["h"], o["w"])
                z = F.max_pool2d(z, 2)
                banks[1 - o["bank"]].write(o["oy"], o["ox"], z)
            elif tag == "b2w":
                z = banks[o["bank"]].read(o["sy"], o["sx"], o["h"], o["w"])
                if qat:
                    z = half_ste(z)
                work[:, torch.as_tensor(o["idx_stack"], device=dev)] = \
                    z[:, o["lane_order"]]
            elif tag == "w2b":
                h, w = o["h"], o["w"]
                tile = torch.zeros(n, 16, h, w, device=dev)
                tile[:, o["lane_order"]] = work[:, torch.as_tensor(
                    o["idx_stack"], device=dev)]
                banks[0].write(o["sy"], o["sx"], tile)
            elif tag == "b2h":
                z = banks[o["bank"]].read(o["sy"], o["sx"], o["h"], o["w"])
                head[:, torch.as_tensor(o["idx_stack"], device=dev)] = \
                    z[:, o["lane_order"]]
            else:
                raise ValueError(tag)
        fine = head[:, :16896 // 2].reshape(n, 22, 16, 24)
        coarse = head[:, 16896 // 2:].reshape(n, 33, 8, 16)[:, :, :, :12]
        if return_banks:
            return fine, coarse, banks, head
        return fine, coarse

    # ------------------------------------------------------------------
    def repack(self, path=None):
        body = C.repack_weights(self.weight.detach().float().cpu().numpy(),
                                self.bias.detach().float().cpu().numpy(),
                                self.template)
        if path is not None:
            pathlib.Path(path).write_bytes(body)
        return body


def load_mirror(body_path=None, offset=None, device="cuda") -> PhysicalMirror:
    if body_path is None:
        body, _ = C.load_container_body(C.V2_BIN, 0x40)
    else:
        body, _ = C.load_container_body(body_path, offset)
    m = PhysicalMirror(body, device=device)
    return m

