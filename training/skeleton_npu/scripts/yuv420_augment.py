#!/usr/bin/env python3
"""
yuv420_augment.py -- NP2K-faithful geometric, photometric & occlusion augmentation.

The Z8 ARM64 wrapper hands 384x256 3-plane 8-bit **planar YUV 4:2:0** buffers
to the CEVA DSP preprocessor, and the DSP converts planar YUV 4:2:0 into
**BGR in ``[0, 1]``** before feeding ``layer1-conv`` (quantized by
``DATA_INPUT_SCALE = 1.01 / 32768.0``, proven on 100 real CUB-200 test images).

This module therefore:
* converts RGB to exact BT.601 / BT.709 planar YUV420 (2x2 chroma subsampling)
  and back, outputting the silicon-exact 3-channel **BGR ``[0, 1]``** tensor;
* applies geometric augmentations (horizontal flip with left/right keypoint
  swap, random scale/crop/shift, and distant small-subject canvas shrink);
* applies photometric & occlusion augmentations:
  - **bark / tree-strip vertical occlusion** with hard-negative visibility
    (occluded eye -> ``v = 0``, while visible eye + nose + shoulders stay 1),
  - defocus blur,
  - linear motion blur (20 fps head sway / bird panning),
  - high-ISO Poisson-Gaussian noise,
  - backlight contrast compression.

Pure numpy + Pillow (no OpenCV dependency).
"""

from __future__ import annotations

import argparse
import math
import sys
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter

__all__ = [
    "rgb_to_yuv420", "yuv420_to_rgb", "to_np2k_input", "yuv420_planes",
    "random_horizontal_flip", "random_scale_crop_shift",
    "bark_strip_occlusion", "defocus_blur", "linear_motion_blur",
    "poisson_gaussian_noise", "backlight_contrast_compression",
    "augment_sample", "BT601", "BT709",
]

# --------------------------------------------------------------------------
# BT.601 / BT.709
# --------------------------------------------------------------------------
BT601 = np.array([
    [0.299000, 0.587000, 0.114000],
    [-0.168736, -0.331264, 0.500000],
    [0.500000, -0.418688, -0.081312],
], dtype=np.float64)
BT709 = np.array([
    [0.212600, 0.715200, 0.072200],
    [-0.114572, -0.385428, 0.500000],
    [0.500000, -0.454153, -0.045847],
], dtype=np.float64)

_MATRICES = {"bt601": BT601, "bt709": BT709}


def _as_float_rgb(rgb: np.ndarray) -> np.ndarray:
    a = np.asarray(rgb)
    if a.dtype == np.uint8:
        return a.astype(np.float64) / 255.0
    a = a.astype(np.float64)
    if a.max(initial=0.0) > 1.5:
        a = a / 255.0
    return np.clip(a, 0.0, 1.0)


def _chroma_down(u: np.ndarray) -> np.ndarray:
    h, w = u.shape
    ph, pw = h % 2, w % 2
    if ph or pw:
        u = np.pad(u, ((0, ph), (0, pw)), mode="edge")
        h, w = u.shape
    return u.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))


def _chroma_up(u: np.ndarray, h: int, w: int) -> np.ndarray:
    up = np.repeat(np.repeat(u, 2, axis=0), 2, axis=1)
    return up[:h, :w]


def rgb_to_yuv420(rgb: np.ndarray, matrix: str = "bt601",
                  limited: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RGB ``(H,W,3)`` -> planar YUV420 ``(Y,U,V)`` uint8."""
    m = _MATRICES[matrix.lower()]
    a = _as_float_rgb(rgb)
    h, w, _ = a.shape
    yuv = a.reshape(-1, 3) @ m.T
    y = yuv[:, 0].reshape(h, w)
    u = yuv[:, 1].reshape(h, w) + 0.5
    v = yuv[:, 2].reshape(h, w) + 0.5
    u = _chroma_down(u)
    v = _chroma_down(v)
    if limited:
        y = 16.0 + 219.0 * np.clip(y, 0.0, 1.0)
        u = 16.0 + 224.0 * np.clip(u, 0.0, 1.0)
        v = 16.0 + 224.0 * np.clip(v, 0.0, 1.0)
    else:
        y = 255.0 * np.clip(y, 0.0, 1.0)
        u = 255.0 * np.clip(u, 0.0, 1.0)
        v = 255.0 * np.clip(v, 0.0, 1.0)
    return (np.clip(np.rint(y), 0, 255).astype(np.uint8),
            np.clip(np.rint(u), 0, 255).astype(np.uint8),
            np.clip(np.rint(v), 0, 255).astype(np.uint8))


def yuv420_to_rgb(y: np.ndarray, u: np.ndarray, v: np.ndarray,
                  matrix: str = "bt601",
                  limited: bool = True) -> np.ndarray:
    """Inverse of :func:`rgb_to_yuv420` (chroma nearest-neighbour upsample)."""
    m = _MATRICES[matrix.lower()]
    h, w = y.shape
    yf = y.astype(np.float64) / 255.0
    uf = _chroma_up(u.astype(np.float64) / 255.0, h, w)
    vf = _chroma_up(v.astype(np.float64) / 255.0, h, w)
    if limited:
        yf = (yf * 255.0 - 16.0) / 219.0
        uf = (uf * 255.0 - 16.0) / 224.0 - 0.5
        vf = (vf * 255.0 - 16.0) / 224.0 - 0.5
    else:
        uf = uf - 0.5
        vf = vf - 0.5
    yuv = np.stack([yf, uf, vf], axis=-1).reshape(-1, 3)
    rgb = yuv @ np.linalg.inv(m).T
    return np.clip(rgb.reshape(h, w, 3), 0.0, 1.0)


def yuv420_planes(rgb: np.ndarray, matrix: str = "bt601",
                  limited: bool = True) -> bytes:
    """Contiguous planar YUV420 bytes (Y | U | V), the NP2K plane layout."""
    y, u, v = rgb_to_yuv420(rgb, matrix, limited)
    return y.tobytes() + u.tobytes() + v.tobytes()


def to_np2k_input(rgb: np.ndarray, matrix: str = "bt601",
                  limited: bool = True) -> np.ndarray:
    """RGB ``(H,W,3)`` -> ``(3,H,W)`` float32 **BGR** tensor in ``[0, 1]``.

    Simulates the real Z8 ISP -> CEVA DSP path: 8-bit planar YUV 4:2:0
    subsampling (2x2 chroma average, BT.601 limited range by default) followed
    by DSP YUV->BGR conversion into ``[0, 1]`` (quantized by ``1.01 / 32768``
    inside ``layer1-conv``).
    """
    y, u, v = rgb_to_yuv420(rgb, matrix, limited)
    rgb_sub = yuv420_to_rgb(y, u, v, matrix, limited)
    bgr = rgb_sub[:, :, ::-1].transpose(2, 0, 1).copy()
    return np.clip(bgr, 0.0, 1.0).astype(np.float32)


def _to_uint8(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img)
    if a.dtype == np.uint8:
        return a
    return np.clip(np.rint(_as_float_rgb(a) * 255.0), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# geometric augmentations (single- or multi-instance keypoints + xywh boxes)
# --------------------------------------------------------------------------
def random_horizontal_flip(
    image: np.ndarray,
    keypoints: np.ndarray,
    visibility: np.ndarray,
    boxes: Optional[np.ndarray] = None,
    flip_pairs: Sequence[Tuple[int, int]] = (),
    rng: Optional[np.random.Generator] = None,
    p: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], bool]:
    """Horizontally flip image, keypoints ``(..., K, 2)``, visibility ``(..., K)``
    and optional ``(M, 4)`` ``[x, y, w, h]`` boxes, swapping left/right pairs."""
    rng = rng or np.random.default_rng()
    out = _to_uint8(image)
    kps = np.asarray(keypoints, dtype=np.float64).copy()
    vis = np.asarray(visibility, dtype=np.float64).copy()
    bxs = None if boxes is None else np.asarray(boxes, dtype=np.float64).copy()
    if rng.random() >= p:
        return out, kps, vis, bxs, False

    w = out.shape[1]
    out = out[:, ::-1, :].copy()
    if kps.size > 0:
        kps[..., 0] = (w - 1.0) - kps[..., 0]
        for a, b in flip_pairs:
            if a < kps.shape[-2] and b < kps.shape[-2]:
                tmp_k = kps[..., a, :].copy()
                kps[..., a, :] = kps[..., b, :]
                kps[..., b, :] = tmp_k
                tmp_v = vis[..., a].copy()
                vis[..., a] = vis[..., b]
                vis[..., b] = tmp_v
    if bxs is not None and bxs.size > 0:
        bxs[..., 0] = w - (bxs[..., 0] + bxs[..., 2])
    return out, kps, vis, bxs, True


def _synthetic_foliage_canvas(h: int, w: int, src: np.ndarray,
                              rng: np.random.Generator) -> np.ndarray:
    """Natural bokeh-like background canvas derived from the source image."""
    im = Image.fromarray(src)
    small = im.resize((max(8, w // 8), max(8, h // 8)), Image.BILINEAR)
    bg = small.filter(ImageFilter.GaussianBlur(radius=2.5)).resize((w, h), Image.BILINEAR)
    arr = np.asarray(bg, dtype=np.float64)
    # slight random exposure/tint jitter so edges blend naturally
    gain = rng.uniform(0.65, 1.15, size=(1, 1, 3))
    arr = np.clip(arr * gain + rng.normal(0.0, 4.0, arr.shape), 0, 255)
    return arr.astype(np.uint8)


def random_scale_crop_shift(
    image: np.ndarray,
    keypoints: np.ndarray,
    visibility: np.ndarray,
    boxes: Optional[np.ndarray] = None,
    out_size: Tuple[int, int] = (384, 256),
    scale_range: Tuple[float, float] = (0.75, 1.25),
    distant_prob: float = 0.25,
    distant_scale: Tuple[float, float] = (0.35, 0.70),
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], str]:
    """Random scale/shift crop OR distant small-subject placement on a bokeh canvas.

    Parameters
    ----------
    out_size : ``(W, H)`` output size in pixels.
    keypoints : ``(K, 2)`` or ``(N, K, 2)`` in pixel coords of ``image``.
    boxes : optional ``(M, 4)`` ``[x, y, w, h]`` in pixel coords of ``image``.
    """
    rng = rng or np.random.default_rng()
    src = _to_uint8(image)
    oh, ow = src.shape[:2]
    W, H = int(out_size[0]), int(out_size[1])
    kps = np.asarray(keypoints, dtype=np.float64).copy()
    vis = np.asarray(visibility, dtype=np.float64).copy()
    bxs = None if boxes is None else np.asarray(boxes, dtype=np.float64).copy()

    # First normalize into out_size coordinate space
    sx0 = W / max(float(ow), 1.0)
    sy0 = H / max(float(oh), 1.0)
    if (ow, oh) != (W, H):
        src = np.asarray(Image.fromarray(src).resize((W, H), Image.BILINEAR), dtype=np.uint8)
        if kps.size > 0:
            kps[..., 0] *= sx0
            kps[..., 1] *= sy0
        if bxs is not None and bxs.size > 0:
            bxs[..., 0] *= sx0
            bxs[..., 1] *= sy0
            bxs[..., 2] *= sx0
            bxs[..., 3] *= sy0

    use_distant = rng.random() < distant_prob
    if use_distant:
        sc = float(rng.uniform(distant_scale[0], distant_scale[1]))
        mode = "distant"
    else:
        sc = float(rng.uniform(scale_range[0], scale_range[1]))
        mode = "scale"

    nw = max(16, int(round(W * sc)))
    nh = max(16, int(round(H * sc)))
    resized = np.asarray(Image.fromarray(src).resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
    s_eff_x = nw / float(W)
    s_eff_y = nh / float(H)

    if sc <= 1.0:
        canvas = _synthetic_foliage_canvas(H, W, src, rng)
        dx = int(rng.integers(0, max(1, W - nw + 1)))
        dy = int(rng.integers(0, max(1, H - nh + 1)))
        canvas[dy:dy + nh, dx:dx + nw] = resized
        ox, oy = float(dx), float(dy)
    else:
        cx0 = int(rng.integers(0, max(1, nw - W + 1)))
        cy0 = int(rng.integers(0, max(1, nh - H + 1)))
        canvas = resized[cy0:cy0 + H, cx0:cx0 + W].copy()
        ox, oy = -float(cx0), -float(cy0)

    if kps.size > 0:
        kps[..., 0] = kps[..., 0] * s_eff_x + ox
        kps[..., 1] = kps[..., 1] * s_eff_y + oy
        oob = (kps[..., 0] < 0.0) | (kps[..., 0] >= W) | (kps[..., 1] < 0.0) | (kps[..., 1] >= H)
        vis = np.where(oob, 0.0, vis)

    if bxs is not None and bxs.size > 0:
        x1 = np.clip(bxs[..., 0] * s_eff_x + ox, 0.0, float(W))
        y1 = np.clip(bxs[..., 1] * s_eff_y + oy, 0.0, float(H))
        x2 = np.clip((bxs[..., 0] + bxs[..., 2]) * s_eff_x + ox, 0.0, float(W))
        y2 = np.clip((bxs[..., 1] + bxs[..., 3]) * s_eff_y + oy, 0.0, float(H))
        bxs[..., 0] = x1
        bxs[..., 1] = y1
        bxs[..., 2] = np.maximum(0.0, x2 - x1)
        bxs[..., 3] = np.maximum(0.0, y2 - y1)

    return canvas, kps, vis, bxs, mode


# --------------------------------------------------------------------------
# photometric + occlusion augmentations
# --------------------------------------------------------------------------
def defocus_blur(image: np.ndarray, radius: float = 2.0) -> np.ndarray:
    """Disk/gaussian defocus (Pillow GaussianBlur)."""
    if radius <= 0:
        return image
    im = Image.fromarray(_to_uint8(image))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(radius=float(radius))))


def linear_motion_blur(image: np.ndarray, length: int = 9,
                       angle_deg: float = 0.0) -> np.ndarray:
    """Linear motion blur along ``angle_deg`` (0 = +x), 20 fps head sway."""
    length = int(max(1, length))
    if length == 1:
        return image
    a = _to_uint8(image).astype(np.float64)
    th = math.radians(angle_deg)
    dx, dy = math.cos(th), math.sin(th)
    acc = np.zeros_like(a)
    for t in range(length):
        off = t - (length - 1) / 2.0
        sx = int(round(dx * off))
        sy = int(round(dy * off))
        acc += np.roll(np.roll(a, sy, axis=0), sx, axis=1)
    return np.clip(acc / length, 0, 255).astype(np.uint8)


def poisson_gaussian_noise(image: np.ndarray, iso: float = 800.0,
                           rng: Optional[np.random.Generator] = None,
                           read_sigma: float = 2.0) -> np.ndarray:
    """High-ISO shot (Poisson) + read (Gaussian) noise."""
    rng = rng or np.random.default_rng()
    a = _to_uint8(image).astype(np.float64) / 255.0
    photons = 10.0 ** (5.0 - 2.0 * (math.log10(max(iso, 50.0)) - 2.0) / 1.8)
    photons = float(np.clip(photons, 30.0, 20000.0))
    shot = rng.poisson(np.clip(a, 0, 1) * photons) / photons
    sigma = (read_sigma / 255.0) * (iso / 800.0) ** 0.5
    out = shot + rng.normal(0.0, sigma, shot.shape)
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


def backlight_contrast_compression(image: np.ndarray,
                                   strength: float = 0.6) -> np.ndarray:
    """Strong backlight: lifted shadows + compressed highlight contrast."""
    a = _to_uint8(image).astype(np.float64) / 255.0
    lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    mean = float(lum.mean())
    compressed = mean + (a - mean) * (1.0 - 0.55 * strength)
    lift = 0.12 * strength
    out = compressed + lift * (1.0 - compressed)
    h, w, _ = out.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 +
                ((yy - h / 2) / (h / 2)) ** 2)
    vig = 1.0 - 0.18 * strength * np.clip(r - 0.55, 0.0, 1.0)
    out = out * vig[..., None]
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


def _bark_texture(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Vertical bark ridges: low-frequency brown + fine streak noise."""
    base = np.array([rng.uniform(0.18, 0.34), rng.uniform(0.13, 0.24),
                     rng.uniform(0.08, 0.16)])
    yy = np.linspace(0.0, 1.0, h)[:, None]
    xx = np.linspace(0.0, 1.0, w)[None, :]
    ridges = 0.5 + 0.5 * np.sin(2 * np.pi * (xx * rng.uniform(3, 9) +
                                             rng.uniform(0, 1)))
    grain = rng.normal(0.0, 0.06, (h, w))
    shade = 0.75 + 0.25 * ridges + grain + 0.08 * np.sin(6 * yy)
    tex = np.clip(base[None, None, :] * shade[..., None], 0.0, 1.0)
    return (tex * 255.0).astype(np.uint8)


def bark_strip_occlusion(image: np.ndarray,
                         keypoints: np.ndarray,
                         visibility: np.ndarray,
                         rng: Optional[np.random.Generator] = None,
                         n_strips: Optional[int] = None,
                         width_range: Tuple[float, float] = (0.10, 0.24),
                         protect: Iterable[int] = (),
                         force_occlude: Optional[int] = None,
                         ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """Paste vertical bark / tree strips and zero the occluded keypoints.

    Supports both single-instance ``(K, 2)`` and multi-instance ``(N, K, 2)``
    keypoints.  ``protect`` and ``force_occlude`` refer to keypoint index
    ``0..K-1`` (for multi-instance, ``force_occlude`` targets the first
    instance that has that keypoint visible).
    """
    rng = rng or np.random.default_rng()
    out = _to_uint8(image).copy()
    kps = np.asarray(keypoints, dtype=np.float64).copy()
    vis = np.asarray(visibility, dtype=np.float64).copy()
    h, w = out.shape[:2]
    protect_set = set(int(i) for i in protect)
    n = int(rng.integers(1, 3)) if n_strips is None else int(n_strips)
    strips: List[Tuple[int, int]] = []

    is_multi = kps.ndim == 3
    kps_3d = kps if is_multi else kps[None, ...]
    vis_2d = vis if is_multi else vis.reshape(1, -1)

    def add_strip(x0: int, x1: int) -> None:
        x0 = int(max(0, min(w - 2, x0)))
        x1 = int(max(x0 + 2, min(w, x1)))
        strips.append((x0, x1))
        tex = _bark_texture(h, x1 - x0, rng)
        out[:, x0:x1] = tex
        rim = int(rng.integers(1, 3))
        if x0 + rim <= w:
            out[:, x0:x0 + rim] = np.clip(
                out[:, x0:x0 + rim].astype(np.int16) + 35, 0, 255).astype(np.uint8)

    if force_occlude is not None and kps_3d.shape[0] > 0 and 0 <= force_occlude < kps_3d.shape[1]:
        # find first instance with force_occlude visible
        cand = [idx for idx in range(kps_3d.shape[0]) if vis_2d[idx, force_occlude] > 0]
        if cand:
            ci = cand[0]
            cx = int(kps_3d[ci, force_occlude, 0])
            cw = int(rng.uniform(*width_range) * w)
            # Place strip covering force_occlude while trying not to cover protect points
            if cx < w // 2:
                add_strip(cx - int(cw * 0.75), cx + int(cw * 0.25) + 4)
            else:
                add_strip(cx - int(cw * 0.25) - 4, cx + int(cw * 0.75))
            if not (strips[0][0] <= cx < strips[0][1]):
                add_strip(cx - cw // 2, cx + cw // 2 + 4)
            n = max(0, n - 1)

    for _ in range(n):
        cw = int(rng.uniform(*width_range) * w)
        x0 = int(rng.integers(0, max(1, w - cw)))
        add_strip(x0, x0 + cw)

    for inst in range(kps_3d.shape[0]):
        for j in range(kps_3d.shape[1]):
            if j in protect_set:
                continue
            x, y = kps_3d[inst, j]
            if 0 <= x < w and any(a <= x < b for a, b in strips):
                vis_2d[inst, j] = 0.0

    if not is_multi:
        kps = kps_3d[0]
        vis = vis_2d[0]
    else:
        kps = kps_3d
        vis = vis_2d
    return out, kps, vis, strips


def augment_sample(rgb: np.ndarray, keypoints: np.ndarray,
                   visibility: np.ndarray,
                   rng: Optional[np.random.Generator] = None,
                   enable_bark: bool = True,
                   bark_prob: float = 0.65,
                   protect: Iterable[int] = (),
                   force_occlude: Optional[int] = None,
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Full photometric + occlusion pipeline used by both trainers."""
    rng = rng or np.random.default_rng()
    meta: dict = {"strips": [], "applied": []}
    img = _to_uint8(rgb)
    kps = np.asarray(keypoints, dtype=np.float64).copy()
    vis = np.asarray(visibility, dtype=np.float64).copy()

    if enable_bark and rng.random() < bark_prob:
        img, kps, vis, strips = bark_strip_occlusion(
            img, kps, vis, rng=rng, protect=protect,
            force_occlude=force_occlude)
        meta["strips"] = strips
        meta["applied"].append("bark")

    if rng.random() < 0.30:
        img = defocus_blur(img, rng.uniform(0.5, 2.2))
        meta["applied"].append("defocus")
    if rng.random() < 0.45:
        img = linear_motion_blur(img, int(rng.integers(3, 13)),
                                 rng.uniform(-25, 25))
        meta["applied"].append("motion")
    if rng.random() < 0.50:
        img = poisson_gaussian_noise(img, rng.uniform(200, 6400), rng=rng)
        meta["applied"].append("noise")
    if rng.random() < 0.30:
        img = backlight_contrast_compression(img, rng.uniform(0.20, 0.85))
        meta["applied"].append("backlight")
    return img, kps, vis, meta


# --------------------------------------------------------------------------
# selftest
# --------------------------------------------------------------------------
def _selftest() -> int:
    rng = np.random.default_rng(7)
    h, w = 256, 384
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.stack([
        128 + 80 * np.sin(xx / 40.0),
        128 + 80 * np.cos(yy / 30.0),
        128 + 60 * np.sin((xx + yy) / 55.0),
    ], axis=-1)
    img = np.clip(img, 0, 255).astype(np.uint8)
    kps = np.array([[90, 70], [280, 70], [180, 120], [120, 170], [240, 170],
                    [180, 175], [55, 120], [320, 120], [45, 240], [330, 240]],
                   dtype=np.float64)
    vis = np.ones(len(kps))
    box = np.array([[40.0, 50.0, 290.0, 190.0]], dtype=np.float64)

    ok = True
    for matrix in ("bt601", "bt709"):
        y, u, v = rgb_to_yuv420(img, matrix=matrix, limited=True)
        assert y.shape == (h, w) and u.shape == (h // 2, w // 2)
        rgb_back = yuv420_to_rgb(y, u, v, matrix=matrix, limited=True)
        mse = float(((rgb_back - img / 255.0) ** 2).mean())
        psnr = 10 * math.log10(1.0 / max(mse, 1e-12))
        print(f"[yuv] {matrix}: Y{y.shape} U{u.shape} V{v.shape} PSNR={psnr:.2f} dB")
        ok &= psnr > 25.0

    t = to_np2k_input(img)
    print(f"[yuv] np2k BGR tensor {t.shape} dtype={t.dtype} range=({t.min():.3f},{t.max():.3f})")
    ok &= t.shape == (3, h, w) and 0.0 <= t.min() and t.max() <= 1.0

    # Verify BGR channel order on pure-red patch (R=255 -> ch2 > 0.90, ch0 < 0.10)
    red = np.zeros((16, 16, 3), dtype=np.uint8)
    red[:, :, 0] = 255
    t_red = to_np2k_input(red)
    bgr_ok = float(t_red[2].mean()) > 0.90 and float(t_red[0].mean()) < 0.10
    print(f"[bgr] pure-red patch means B={t_red[0].mean():.3f} G={t_red[1].mean():.3f} R={t_red[2].mean():.3f} ok={bgr_ok}")
    ok &= bgr_ok

    # Geometric horizontal flip + pair swap check
    f_img, f_kps, f_vis, f_box, flipped = random_horizontal_flip(
        img, kps, vis, box, flip_pairs=((0, 1),), rng=rng, p=1.0)
    flip_ok = (flipped and abs(f_kps[0, 0] - (w - 1 - 280)) < 1e-6 and
               abs(f_kps[1, 0] - (w - 1 - 90)) < 1e-6 and
               abs(f_box[0, 0] - (w - (40 + 290))) < 1e-6)
    print(f"[geo] hflip ok={flip_ok} kp0_x={f_kps[0,0]:.1f} box_x={f_box[0,0]:.1f}")
    ok &= flip_ok

    # Scale / distant crop check
    s_img, s_kps, s_vis, s_box, smode = random_scale_crop_shift(
        img, kps, vis, box, out_size=(384, 256), distant_prob=1.0, rng=rng)
    scale_ok = (s_img.shape == (256, 384, 3) and s_box[0, 2] < box[0, 2])
    print(f"[geo] distant shrink mode={smode} shape={s_img.shape} box_w={s_box[0,2]:.1f}<{box[0,2]:.1f} ok={scale_ok}")
    ok &= scale_ok

    # Multi-instance bark occlusion check
    kps_m = np.stack([kps, kps], axis=0)
    vis_m = np.ones((2, len(kps)), dtype=np.float64)
    occ, k2, v2, strips = bark_strip_occlusion(
        img, kps_m, vis_m, rng=rng, n_strips=1, force_occlude=0, protect=(2, 5, 6))
    bark_ok = (v2[0, 0] == 0.0 and v2[0, 2] == 1.0 and v2[0, 5] == 1.0)
    print(f"[bark] strips={strips} inst0_vis={v2[0].astype(int).tolist()} ok={bark_ok}")
    ok &= bark_ok

    aug, k3, v3, meta = augment_sample(
        img, kps, vis, rng=rng, bark_prob=1.0, protect=(2, 5, 6), force_occlude=0)
    print(f"[aug] pipeline applied={meta['applied']} vis={v3.astype(int).tolist()}")
    ok &= aug.shape == img.shape

    print("YUV420 AUGMENT SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
