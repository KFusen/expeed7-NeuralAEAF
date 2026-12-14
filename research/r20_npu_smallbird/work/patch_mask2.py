import pathlib
p=pathlib.Path("scripts/r20_data.py"); s=p.read_text(encoding="utf-8")
old='''    if mask == "ellipse":
        yy, xx = np.mgrid[0:oh, 0:ow].astype(np.float32)
        rx, ry = 0.68 * ow, 0.68 * oh
        r = np.sqrt(((xx - (ow - 1) / 2.0) / rx) ** 2 +
                    ((yy - (oh - 1) / 2.0) / ry) ** 2)
        alpha = np.clip((1.0 - r) / 0.30, 0.0, 1.0)[..., None]
    else:
        alpha = _feather_alpha(oh, ow, alpha_frac)[..., None]
    arr = np.asarray(patch, np.float32)
    px, py = int(paste_xy[0]), int(paste_xy[1])
    px = min(max(0, px), max(0, NATIVE_W - ow))
    py = min(max(0, py), max(0, NATIVE_H - oh))
    base = np.asarray(canvas, np.float32)
    roi = base[py:py + oh, px:px + ow]
    base[py:py + oh, px:px + ow] = arr * alpha + roi * (1.0 - alpha)'''
new='''    if mask == "ellipse":
        # superellipse (n=6): rounded patch, corners faded, edge midpoints
        # opaque so wing tips near the body-box border survive
        yy, xx = np.mgrid[0:oh, 0:ow].astype(np.float32)
        rx, ry = 0.60 * ow, 0.60 * oh
        s = (np.abs(xx - (ow - 1) / 2.0) / rx) ** 6 + \\
            (np.abs(yy - (oh - 1) / 2.0) / ry) ** 6
        alpha = np.clip((1.0 - s) / 0.22, 0.0, 1.0)[..., None]
    else:
        alpha = _feather_alpha(oh, ow, alpha_frac)[..., None]
    arr = np.asarray(patch, np.float32)
    px, py = int(paste_xy[0]), int(paste_xy[1])
    px = min(max(0, px), max(0, NATIVE_W - ow))
    py = min(max(0, py), max(0, NATIVE_H - oh))
    base = np.asarray(canvas, np.float32)
    roi = base[py:py + oh, px:px + ow]
    if mask != "rect":
        border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], 0)
        off = 0.7 * (roi.reshape(-1, 3).mean(0) - border.mean(0))
        arr = np.clip(arr + off[None, None, :], 0, 255)
    base[py:py + oh, px:px + ow] = arr * alpha + roi * (1.0 - alpha)'''
assert old in s
s=s.replace(old,new)
p.write_text(s,encoding="utf-8")
print("ok")
