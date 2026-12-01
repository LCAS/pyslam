"""[KSI-bench R4-5 B2] Spatial-semantic loop signature - pure numpy, no SLAM/C++ dependency so it can be
imported standalone (e.g. by the controlled unit test) and by the loop-closing pipeline.

Supports both:
  - 2-D image-grid layout signature (compute_b2_sem_sig)
  - 3-D metric ground-plane trunk-structure signature (compute_b2_sem_sig_3d)
and works from either ``kps_sem_weight`` OR ``kps_sem_idx`` (so loop validation
does not depend on KSI_SEM_WEIGHT=1 being enabled).
"""
from __future__ import annotations

import numpy as np


def _resolve_sem_excess(w, sem_idx, n_kps: int):
    """Return (sem_mask [N bool], excess [N float32]) or (None, None) if absent."""
    if w is not None and w.size == n_kps:
        sem_mask = np.abs(w - 1.0) > 1e-6
        if np.any(sem_mask):
            return sem_mask, np.abs(w - 1.0).astype(np.float32)
    if sem_idx is not None and sem_idx.size == n_kps:
        sem_mask = sem_idx >= 0
        if np.any(sem_mask):
            return sem_mask, sem_mask.astype(np.float32)
    return None, None


def compute_b2_sem_sig(kps, kps_sem_weight=None, img=None, G=4, kps_sem_idx=None, shape=None):
    w = np.asarray(kps_sem_weight, dtype=np.float32) if kps_sem_weight is not None else None
    si = np.asarray(kps_sem_idx, dtype=np.int32) if kps_sem_idx is not None else None
    k = np.asarray(kps, dtype=np.float32) if kps is not None else None
    if k is None or len(k) == 0:
        return None
    sem_mask, excess = _resolve_sem_excess(w, si, len(k))
    if sem_mask is None:
        return None
    frac_sem = float(np.count_nonzero(sem_mask)) / float(len(k))
    mean_w = float(w[sem_mask].mean()) if (w is not None and w.size == len(k)) else 1.5
    frac_dyn = float(np.count_nonzero(w < 1.0)) / float(len(k)) if (w is not None and w.size == len(k)) else 0.0
    if shape is not None and len(shape) >= 2:
        H, Wd = float(shape[0]), float(shape[1])
    elif img is not None and hasattr(img, "shape"):
        H, Wd = float(img.shape[0]), float(img.shape[1])
    else:
        H, Wd = float(k[:, 1].max() + 1.0), float(k[:, 0].max() + 1.0)
    grid = np.zeros((G, G), np.float32)
    xs = np.clip((k[sem_mask, 0] / max(Wd, 1e-3) * G).astype(int), 0, G - 1)
    ys = np.clip((k[sem_mask, 1] / max(H, 1e-3) * G).astype(int), 0, G - 1)
    for gx, gy, e in zip(xs, ys, excess[sem_mask]):
        grid[gy, gx] += float(e)
    s = grid.sum()
    if s > 1e-9:
        grid /= s
    return np.concatenate([np.array([frac_sem, mean_w, frac_dyn], np.float32), grid.reshape(-1)])


def b2_layout_similarity(sig1, sig2):
    """Histogram intersection in [0,1] of the SPATIAL-LAYOUT part (grid, dims 3:)."""
    if sig1 is None or sig2 is None:
        return None
    g1 = np.asarray(sig1)[3:]
    g2 = np.asarray(sig2)[3:]
    if g1.size != g2.size or g1.size == 0:
        return None
    return float(np.minimum(g1, g2).sum())


def compute_b2_sem_sig_3d(
    kps,
    kps_sem_weight=None,
    depths=None,
    fx=None,
    fy=None,
    cx=None,
    cy=None,
    GX=6,
    GZ=6,
    Xmax=4.0,
    Zmax=12.0,
    kps_sem_idx=None,
):
    """3-D metric ground-plane (X, Z) trunk-structure signature for RGB-D keyframes."""
    w = np.asarray(kps_sem_weight, dtype=np.float32) if kps_sem_weight is not None else None
    si = np.asarray(kps_sem_idx, dtype=np.int32) if kps_sem_idx is not None else None
    k = np.asarray(kps, dtype=np.float32) if kps is not None else None
    d = np.asarray(depths, dtype=np.float32) if depths is not None else None
    if k is None or d is None or len(k) == 0 or len(d) != len(k) or fx is None or cx is None:
        return None
    sem_mask, excess = _resolve_sem_excess(w, si, len(k))
    if sem_mask is None:
        return None
    sem = sem_mask & (d > 0.0) & np.isfinite(d)
    if not np.any(sem):
        return None
    u = k[sem, 0]
    Z = d[sem]
    X = (u - float(cx)) * Z / float(fx)
    grid = np.zeros((GZ, GX), np.float32)
    xi = np.clip(((X + Xmax) / (2 * Xmax) * GX).astype(int), 0, GX - 1)
    zi = np.clip((Z / Zmax * GZ).astype(int), 0, GZ - 1)
    for a, b, e in zip(zi, xi, excess[sem]):
        grid[a, b] += float(e)
    s = grid.sum()
    if s > 1e-9:
        grid /= s
    return grid.reshape(-1)


def b2_sig3d_similarity(sig1, sig2):
    """Histogram intersection in [0,1] of two 3-D metric signatures."""
    if sig1 is None or sig2 is None:
        return None
    a = np.asarray(sig1)
    b = np.asarray(sig2)
    if a.size != b.size or a.size == 0:
        return None
    return float(np.minimum(a, b).sum())
