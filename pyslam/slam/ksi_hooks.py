"""Shared KSI semantic-SLAM hooks for pySLAM Frame, MapPoint, and ProjectionMatcher.

Concentrates KSI-specific metadata propagation, pair matching, projection semantic
gating (with unmasked SuperPoint fallback), and medoid descriptor selection in one
module so upstream pySLAM files stay concise and easy to rebase.
"""
from __future__ import annotations

import os

import numpy as np

from pyslam.config_parameters import Parameters


KSI_MATCH_DES_SP: bool = os.environ.get("KSI_MATCH_DES_SP") == "1"


def match_descriptors(frame) -> np.ndarray:
    """Select raw SuperPoint descriptors for matching when available and enabled."""
    if KSI_MATCH_DES_SP:
        des_sp = getattr(frame, "des_sp", None)
        if des_sp is not None:
            return des_sp
    return frame.des


def mp_descriptor_distance(mp, frame, idx: int) -> float:
    """Compare a map point and keypoint in the same descriptor space."""
    if KSI_MATCH_DES_SP and getattr(mp, "des_sp", None) is not None:
        des_sp = getattr(frame, "des_sp", None)
        if des_sp is not None:
            return mp.min_des_sp_distance(des_sp[idx])
    return mp.min_des_distance(frame.des[idx])


def init_frame_ksi_metadata(frame, detector, num_kps: int) -> None:
    """Copy KSI per-keypoint semantic/raw-descriptor arrays from detector onto Frame."""
    if detector is None:
        return
    if num_kps > 0:
        _idx = getattr(detector, "last_sem_indexes", None)
        if _idx is not None and len(_idx) == num_kps:
            frame.kps_sem_idx = np.ascontiguousarray(np.asarray(_idx, dtype=np.int32))
            frame.kps_on_instance = (frame.kps_sem_idx >= 0).astype(np.uint8)
        _cls = getattr(detector, "last_sem_classes", None)
        if _cls is not None and len(_cls) == num_kps:
            frame.kps_sem_class = np.ascontiguousarray(np.asarray(_cls, dtype=np.int32))
        _conf = getattr(detector, "last_sem_confs", None)
        if _conf is not None and len(_conf) == num_kps:
            frame.kps_sem_conf = np.ascontiguousarray(np.asarray(_conf, dtype=np.float32))
        _des_sp = getattr(detector, "last_des_sp", None)
        if _des_sp is not None and len(_des_sp) == num_kps:
            frame.des_sp = np.ascontiguousarray(np.asarray(_des_sp, dtype=np.float32))
        _kps_sem = getattr(detector, "last_kps_sem", None)
        if _kps_sem is not None and len(_kps_sem) == num_kps:
            frame.kps_sem = np.ascontiguousarray(np.asarray(_kps_sem, dtype=np.float32).copy())
        _w = getattr(detector, "last_sem_weight", None)
        if _w is not None and len(_w) == num_kps:
            frame.kps_sem_weight = np.ascontiguousarray(np.asarray(_w, dtype=np.float32))
    else:
        if getattr(detector, "last_sem_indexes", None) is not None:
            frame.kps_sem_idx = np.zeros((0,), dtype=np.int32)
            frame.kps_on_instance = np.zeros((0,), dtype=np.uint8)
        if getattr(detector, "last_sem_classes", None) is not None:
            frame.kps_sem_class = np.zeros((0,), dtype=np.int32)
        if getattr(detector, "last_sem_confs", None) is not None:
            frame.kps_sem_conf = np.zeros((0,), dtype=np.float32)
        _des_sp = getattr(detector, "last_des_sp", None)
        if _des_sp is not None:
            des_dim = _des_sp.shape[1] if getattr(_des_sp, "ndim", 0) == 2 else 256
            frame.des_sp = np.zeros((0, des_dim), dtype=np.float32)
        _kps_sem = getattr(detector, "last_kps_sem", None)
        if _kps_sem is not None:
            sem_dim = _kps_sem.shape[1] if getattr(_kps_sem, "ndim", 0) == 2 else 3
            frame.kps_sem = np.zeros((0, sem_dim), dtype=np.float32)
        if getattr(detector, "last_sem_weight", None) is not None:
            frame.kps_sem_weight = np.zeros((0,), dtype=np.float32)


def init_empty_frame_arrays(frame, detector, has_depth_or_stereo: bool) -> None:
    """Initialize 0-keypoint Frame arrays so KD-trees, matchers, and cleaners stay safe."""
    frame.kps = np.zeros((0, 2), dtype=np.float32)
    frame.kpsu = np.zeros((0, 2), dtype=np.float32)
    frame.kpsn = np.zeros((0, 2), dtype=np.float32)
    frame.kps_scores = np.zeros((0,), dtype=np.float32)
    frame.octaves = np.zeros((0,), dtype=np.uint8)
    frame.sizes = np.zeros((0,), dtype=np.float32)
    frame.angles = np.zeros((0,), dtype=np.float32)
    frame.points = np.empty((0,), dtype=object)
    frame.outliers = np.zeros((0,), dtype=bool)
    if has_depth_or_stereo:
        frame.depths = np.zeros((0,), dtype=float)
        frame.kps_ur = np.zeros((0,), dtype=float)
    init_frame_ksi_metadata(frame, detector, 0)


def match_frame_pair(
    matcher,
    f1,
    f2,
    ratio_test=None,
    update_conf1: bool = True,
    update_conf2: bool = True,
):
    """Run feature matcher on two Frames with full KSI scores/semantics/shape metadata."""
    matching_result = matcher.match(
        f1.img,
        f2.img,
        f1.des,
        f2.des,
        kps1=f1.kps,
        kps2=f2.kps,
        ratio_test=ratio_test,
        scores1=getattr(f1, "kps_scores", None),
        scores2=getattr(f2, "kps_scores", None),
        sem_idx1=getattr(f1, "kps_sem_idx", None),
        sem_idx2=getattr(f2, "kps_sem_idx", None),
        sem_cls1=getattr(f1, "kps_sem_class", None),
        sem_cls2=getattr(f2, "kps_sem_class", None),
        shape1=(f1.camera.height, f1.camera.width) if f1.camera is not None else None,
        shape2=(f2.camera.height, f2.camera.width) if f2.camera is not None else None,
    )
    match_confs = getattr(matching_result, "match_confs", None)
    if match_confs is not None:
        if update_conf1 and hasattr(f1, "update_match_confs"):
            f1.update_match_confs(matching_result.idxs1, match_confs)
        if update_conf2 and hasattr(f2, "update_match_confs"):
            f2.update_match_confs(matching_result.idxs2, match_confs)
    return matching_result


def ksi_gate_projection_candidate(
    use_sem_gate: bool,
    cur_sem_class,
    cur_des_sp,
    kd_idx: int,
    mp,
    mp_sem_cls: int,
    fb_dist: float,
    fb_k_idx: int,
    allow_fallback: bool = True,
) -> tuple[bool, float, int]:
    """Enforce semantic class equality on projection matches with optional unmasked SP fallback."""
    if not use_sem_gate:
        return True, fb_dist, fb_k_idx
    cur_cls = int(cur_sem_class[kd_idx])
    if cur_cls == mp_sem_cls:
        return True, fb_dist, fb_k_idx
    if (
        allow_fallback
        and mp_sem_cls >= 0
        and cur_cls == -1
        and Parameters.kKsiAllowSpFallbackOnUnmasked
        and cur_des_sp is not None
        and getattr(mp, "des_sp", None) is not None
    ):
        d_sp = mp.min_des_sp_distance(cur_des_sp[kd_idx])
        if d_sp < fb_dist:
            fb_dist = d_sp
            fb_k_idx = kd_idx
    return False, fb_dist, fb_k_idx


def ksi_accept_sp_fallback(
    best_k_idx: int, fb_k_idx: int, fb_dist: float, max_descriptor_distance: float
) -> bool:
    """Return True when no same-class match exists and the unmasked SP fallback passes threshold."""
    return (
        best_k_idx == -1
        and fb_k_idx != -1
        and fb_dist < Parameters.kKsiSpFallbackDistScale * max_descriptor_distance
    )


def medoid_descriptor(descriptors: list[np.ndarray], distances_fn) -> np.ndarray | None:
    """Return a copy of the descriptor with minimum median distance to all observations."""
    n = len(descriptors)
    if n == 0:
        return None
    if n == 1:
        return descriptors[0].copy()
    d_mat = np.array([distances_fn(d, descriptors) for d in descriptors])
    best_idx = int(np.argmin(np.median(d_mat, axis=1)))
    return descriptors[best_idx].copy()
