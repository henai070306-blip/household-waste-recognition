# -*- coding: utf-8 -*-
"""Pure-NumPy implementations of the classic descriptors used as the traditional baseline.

skimage's compiled HOG/LBP/GLCM helpers are blocked by this host's application-control
policy, so the descriptors are re-implemented here with explicit, documented parameters.
"""
import numpy as np


def rgb2hsv(a):
    """a: HxWx3 float in [0,1] -> HSV with H in [0,1)."""
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = a.max(-1)
    mn = a.min(-1)
    d = mx - mn
    h = np.zeros_like(mx)
    m = d > 1e-8
    idx = m & (mx == r)
    h[idx] = ((g[idx] - b[idx]) / d[idx]) % 6
    idx = m & (mx == g)
    h[idx] = ((b[idx] - r[idx]) / d[idx]) + 2
    idx = m & (mx == b)
    h[idx] = ((r[idx] - g[idx]) / d[idx]) + 4
    h = h / 6.0
    s = np.where(mx > 1e-8, d / np.maximum(mx, 1e-8), 0.0)
    return np.stack([h, s, mx], -1)


def _gray(im):
    return np.asarray(im.convert("L"), dtype=np.float32) / 255.0


def hog(gray, orientations=9, cell=16, block=2):
    """Dalal-Triggs style HOG with L2-Hys block normalisation."""
    g = gray
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = np.sqrt(gx ** 2 + gy ** 2)
    ang = (np.rad2deg(np.arctan2(gy, gx)) % 180.0)

    H, W = g.shape
    ncy, ncx = H // cell, W // cell
    hist = np.zeros((ncy, ncx, orientations), dtype=np.float32)
    binw = 180.0 / orientations
    pos = ang / binw
    b0 = np.floor(pos).astype(np.int32) % orientations
    b1 = (b0 + 1) % orientations
    w1 = pos - np.floor(pos)
    w0 = 1.0 - w1

    for by in range(ncy):
        for bx in range(ncx):
            sl = (slice(by * cell, (by + 1) * cell), slice(bx * cell, (bx + 1) * cell))
            m = mag[sl].ravel()
            bb0 = b0[sl].ravel()
            bb1 = b1[sl].ravel()
            np.add.at(hist[by, bx], bb0, m * w0[sl].ravel())
            np.add.at(hist[by, bx], bb1, m * w1[sl].ravel())

    out = []
    eps = 1e-6
    for by in range(ncy - block + 1):
        for bx in range(ncx - block + 1):
            v = hist[by:by + block, bx:bx + block].ravel()
            v = v / np.sqrt((v ** 2).sum() + eps)
            v = np.minimum(v, 0.2)
            v = v / np.sqrt((v ** 2).sum() + eps)
            out.append(v)
    return np.concatenate(out).astype(np.float32)


_UNIFORM_LUT = None


def _uniform_lut():
    """10-bin uniform LBP lookup (8-bit codes)."""
    global _UNIFORM_LUT
    if _UNIFORM_LUT is not None:
        return _UNIFORM_LUT
    lut = np.zeros(256, dtype=np.int32)
    for code in range(256):
        bits = [(code >> i) & 1 for i in range(8)]
        trans = sum(1 for i in range(8) if bits[i] != bits[(i + 1) % 8])
        if trans <= 2:
            lut[code] = int(sum(bits))
        else:
            lut[code] = 9
    _UNIFORM_LUT = lut
    return lut


def lbp_hist(gray_u8, grid=3):
    g = gray_u8.astype(np.int16)
    H, W = g.shape
    codes = np.zeros((H - 2, W - 2), dtype=np.uint8)
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for i, (dy, dx) in enumerate(offsets):
        nb = g[1 + dy:H - 1 + dy, 1 + dx:W - 1 + dx]
        codes |= ((nb >= g[1:H - 1, 1:W - 1]).astype(np.uint8) << i)
    mapped = _uniform_lut()[codes]
    h3, w3 = mapped.shape[0] // grid, mapped.shape[1] // grid
    feats = []
    for i in range(grid):
        for j in range(grid):
            patch = mapped[i * h3:(i + 1) * h3, j * w3:(j + 1) * w3]
            h, _ = np.histogram(patch, bins=10, range=(0, 10))
            h = h.astype(np.float32)
            feats.append(h / (h.sum() + 1e-8))
    return np.concatenate(feats)


def glcm_props(gray, levels=32, distances=(1, 3), angles=(0, 45, 90, 135)):
    q = (gray * (levels - 1)).astype(np.int32)
    feats = []
    H, W = q.shape
    for d in distances:
        for ang in angles:
            rad = np.deg2rad(ang)
            dy, dx = int(round(np.sin(rad) * d)), int(round(np.cos(rad) * d))
            a = q[max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)]
            b = q[max(0, -dy):H + min(0, -dy), max(0, -dx):W + min(0, -dx)]
            m = np.zeros((levels, levels), dtype=np.float64)
            np.add.at(m, (a.ravel(), b.ravel()), 1.0)
            m += m.T
            s = m.sum()
            if s == 0:
                feats.append(np.zeros(4, dtype=np.float32))
                continue
            p = m / s
            i_idx = np.arange(levels)[:, None]
            j_idx = np.arange(levels)[None, :]
            contrast = float(((i_idx - j_idx) ** 2 * p).sum())
            homogeneity = float((p / (1.0 + np.abs(i_idx - j_idx))).sum())
            energy = float(np.sqrt((p ** 2).sum()))
            mu_i = (i_idx * p).sum()
            mu_j = (j_idx * p).sum()
            si = np.sqrt(((i_idx - mu_i) ** 2 * p).sum())
            sj = np.sqrt(((j_idx - mu_j) ** 2 * p).sum())
            corr = float((((i_idx - mu_i) * (j_idx - mu_j) * p).sum()) / (si * sj + 1e-8))
            feats.append(np.array([contrast, homogeneity, energy, corr], dtype=np.float32))
    return np.concatenate(feats)


def handcrafted(im, gray128=None):
    """Return the concatenated traditional feature vector for one 224x224 RGB image."""
    a = np.asarray(im, dtype=np.float32) / 255.0
    hsv = rgb2hsv(a)
    feats = []
    for ch, bins in ((0, 32), (1, 16), (2, 16)):
        h, _ = np.histogram(hsv[..., ch], bins=bins, range=(0, 1))
        h = h.astype(np.float32)
        feats.append(h / (h.sum() + 1e-8))
    for arr in (a, hsv):
        for ch in range(3):
            x = arr[..., ch].ravel()
            m, s = x.mean(), x.std() + 1e-8
            feats.append(np.array([m, s, float((((x - m) / s) ** 3).mean())], dtype=np.float32))
    g128 = _gray(im.resize((128, 128)))
    feats.append(hog(g128, orientations=9, cell=16, block=2))
    feats.append(lbp_hist(np.asarray(im.convert("L"), dtype=np.uint8), grid=3))
    g64 = _gray(im.resize((64, 64)))
    feats.append(glcm_props(g64, levels=32, distances=(1, 3), angles=(0, 45, 90, 135)))
    return np.concatenate(feats)
