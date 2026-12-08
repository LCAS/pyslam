"""
* KSI (Keypoint Semantic Integration) feature front-end for pySLAM.
*
* Wraps LCAS/KSI's semantic SuperPoint (https://github.com/LCAS/KSI) as a
* pySLAM BaseFeature2D:  detectAndCompute(frame, mask) -> (list[cv2.KeyPoint], des[N x D]).
*
* Fixes over Temitope's original adapter:
*   1. Expects true BGR colour frames (via FeatureManager.need_color_image=True)
*      so YOLOv9 receives colour information rather than replicated grayscale.
*   2. Runs YOLOv9 on GPU by default (overridable via KSI_YOLO_DEVICE).
*   3. Replaces the O(N*M*P) CPU argwhere loop and per-keypoint semenc loop
*      with an exact vectorized 5x5 <2.0 px lookup and a single batched GPU
*      semenc forward pass over active instance masks.
*   4. Retains per-keypoint semantic mask indexes (`last_sem_indexes`) and real
*      SuperPoint confidence scores (`last_scores`) without hijacking
*      cv2.KeyPoint.response for bundle-adjustment weights.
*   5. Supports `use_semantics=False` (KSI_SP) as a true matched non-semantic
*      SuperPoint control (same detector settings and no +0.5 px shift).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from threading import RLock

import cv2
import numpy as np
import torch
import torch.nn.functional as F

try:
    from pyslam.utilities.logging import Printer
    from .feature_base import BaseFeature2D
except ImportError:  # standalone import for unit tests without pySLAM
    class Printer:  # type: ignore[no-redef]
        @staticmethod
        def green(*args, **kwargs):
            print(*args)

        @staticmethod
        def orange(*args, **kwargs):
            print(*args)

        @staticmethod
        def red(*args, **kwargs):
            print(*args)

    class BaseFeature2D:  # type: ignore[no-redef]
        pass


try:
    from .ksi_semantic_weight import semantic_weight
except ImportError:
    try:
        from ksi_semantic_weight import semantic_weight
    except ImportError:
        semantic_weight = None


kVerbose = False

# Default SemanticBLT classes used by original LCAS/KSI (building + trunk).
DEFAULT_FUSION_CLASSES = [0, 4]
DYNAMIC_CLASSES = {3, 5}  # robot, vehicle

_OFFSETS_5X5 = np.array(
    [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)], dtype=np.int64
)


def resolve_ksi_root() -> str:
    env = os.environ.get("KSI_ROOT", "").strip()
    if env:
        return os.path.expanduser(env)
    here = Path(__file__).resolve()
    candidates = [
        here.parent.parent / "third_party" / "KSI",
        here.parent.parent.parent / "third_party" / "KSI",
        here.parent.parent.parent / "KSI",
        Path.home() / "research" / "KSI",
    ]
    for c in candidates:
        if c.is_dir():
            return str(c)
    return str(candidates[0])


_resolve_ksi_root = resolve_ksi_root


def load_in_ksi_context(device: torch.device, loader_fn, ksi_root: str | None = None):
    """Run loader_fn inside KSI_ROOT on sys.path with device-mapped torch.load."""
    root = ksi_root or resolve_ksi_root()
    if not os.path.isdir(root):
        raise FileNotFoundError(
            f"KSI repo not found at {root} (set KSI_ROOT env var)"
        )
    if root not in sys.path:
        sys.path.insert(0, root)

    orig_torch_load = torch.load

    def _mapped_load(*args, **kwargs):
        kwargs.setdefault("map_location", device)
        return orig_torch_load(*args, **kwargs)

    prev_cwd = os.getcwd()
    try:
        torch.load = _mapped_load
        os.chdir(root)
        return loader_fn(root)
    finally:
        os.chdir(prev_cwd)
        torch.load = orig_torch_load


def _dynamic_keep_mask(
    dyn_m: np.ndarray, pts_xy: np.ndarray, enabled: bool
) -> np.ndarray | None:
    if not enabled or len(dyn_m) == 0 or len(pts_xy) == 0:
        return None
    return ~(assign_nearest_masks_exact(dyn_m, pts_xy, max_dist=2.0) >= 0)


def assign_nearest_masks_exact(
    masks_u8: np.ndarray | None,
    keypoints_xy: np.ndarray,
    max_dist: float = 2.0,
) -> np.ndarray:
    """Exact vectorized equivalent of LCAS/KSI find_nearest_masks_for_keypoints.

    For each keypoint (x, y), finds the lowest-index mask i in ``masks_u8``
    containing at least one pixel with value 255 strictly closer than
    ``max_dist`` (2.0 px Euclidean distance). Returns int64 array of shape (N,)
    with -1 for background keypoints.
    """
    n_kps = len(keypoints_xy)
    if n_kps == 0:
        return np.zeros((0,), dtype=np.int64)
    if masks_u8 is None or masks_u8.ndim != 3 or masks_u8.shape[0] == 0:
        return np.full((n_kps,), -1, dtype=np.int64)

    n_masks, height, width = masks_u8.shape
    masks_bool = masks_u8 == 255
    if not np.any(masks_bool):
        return np.full((n_kps,), -1, dtype=np.int64)

    xs = np.asarray(keypoints_xy[:, 0], dtype=np.float64)
    ys = np.asarray(keypoints_xy[:, 1], dtype=np.float64)
    cx = np.rint(xs).astype(np.int64)
    cy = np.rint(ys).astype(np.int64)

    # Any integer pixel (px, py) with sqrt((py-y)^2 + (px-x)^2) < 2.0 must
    # satisfy |py - round(y)| <= 2 and |px - round(x)| <= 2.
    py = cy[:, None] + _OFFSETS_5X5[None, :, 0]  # (N, 25)
    px = cx[:, None] + _OFFSETS_5X5[None, :, 1]  # (N, 25)
    in_bounds = (py >= 0) & (py < height) & (px >= 0) & (px < width)
    py_c = np.clip(py, 0, height - 1)
    px_c = np.clip(px, 0, width - 1)

    d2_grid = (py.astype(np.float64) - ys[:, None]) ** 2 + (
        px.astype(np.float64) - xs[:, None]
    ) ** 2  # (N, 25)

    hits = masks_bool[:, py_c, px_c] & in_bounds[None, :, :]  # (M, N, 25)
    d2_masked = np.where(hits, d2_grid[None, :, :], np.inf)
    min_d_per_mask = np.sqrt(d2_masked.min(axis=2))  # (M, N)

    best_mask = np.argmin(min_d_per_mask, axis=0)  # earliest mask on ties
    best_dist = min_d_per_mask[best_mask, np.arange(n_kps)]
    return np.where(best_dist < max_dist, best_mask, -1).astype(np.int64)


def fuse_ksi_descriptors_batched(
    sp_desc_nd: torch.Tensor,
    masks_u8: np.ndarray | None,
    mask_indexes: np.ndarray,
    semenc: torch.nn.Module,
    device: torch.device,
    sem_alpha: float | None = None,
) -> np.ndarray:
    """Batched equivalent of LCAS/KSI's per-keypoint semantic descriptor fusion.

    Upstream encodes each active mask (float32 in {0, 255}, interpolated
    bilinearly to 128x128) with ``semenc``, adds the 256-D semantic code to the
    256-D SuperPoint descriptor, and L2-normalizes the resulting (N, 256) array.
    Setting ``sem_alpha`` weights the L2-normalized code before addition.
    """
    if sp_desc_nd.shape[0] == 0:
        return np.zeros((0, sp_desc_nd.shape[1]), dtype=np.float32)

    fused = sp_desc_nd.to(device=device, dtype=torch.float32).clone()
    active_pos = np.flatnonzero(mask_indexes >= 0)
    if active_pos.size > 0 and masks_u8 is not None and masks_u8.shape[0] > 0:
        active_m = mask_indexes[active_pos]
        uniq_m, inv = np.unique(active_m, return_inverse=True)
        # Keep {0.0, 255.0} dynamic range to match LCAS/KSI 256_BN.pth training.
        mask_tensor = torch.from_numpy(masks_u8[uniq_m]).to(
            device=device, dtype=torch.float32
        ).unsqueeze(1)
        mask_128 = F.interpolate(
            mask_tensor, size=(128, 128), mode="bilinear", align_corners=False
        )
        with torch.no_grad():
            encoded = semenc(mask_128)  # (U, 256)
            if sem_alpha is not None:
                encoded = sem_alpha * F.normalize(encoded, p=2, dim=1)
        pos_t = torch.from_numpy(active_pos).to(device=device, dtype=torch.long)
        inv_t = torch.from_numpy(inv).to(device=device, dtype=torch.long)
        fused[pos_t] = fused[pos_t] + encoded[inv_t]

    fused = F.normalize(fused, p=2, dim=1)
    return np.ascontiguousarray(fused.detach().cpu().numpy().astype(np.float32))


def convert_ksi_to_keypoints(
    pts_xy: np.ndarray,
    scores: np.ndarray,
    sem_indexes: np.ndarray | None = None,
    size: float = 20.0,
) -> list[cv2.KeyPoint]:
    """Convert (N, 2) points, detector scores, and mask indexes to cv2.KeyPoint."""
    kps: list[cv2.KeyPoint] = []
    if pts_xy is not None and len(pts_xy) > 0:
        for i, (p, s) in enumerate(zip(pts_xy, scores)):
            kp = cv2.KeyPoint(float(p[0]), float(p[1]), size=size, response=float(s))
            kp.class_id = int(sem_indexes[i]) if sem_indexes is not None else -1
            kps.append(kp)
    return kps


def ksi_superpoint_config(num_features: int) -> dict:
    return {
        "nms_radius": int(os.environ.get("KSI_SP_NMS") or 4),
        "keypoint_threshold": float(os.environ.get("KSI_SP_THRESHOLD") or 0.005),
        "max_keypoints": num_features,
        "remove_borders": 4,
    }


def ksi_sem_alpha_from_env(fast_extractor: bool) -> float | None:
    alpha = os.environ.get("KSI_SEM_ALPHA")
    if not alpha:
        return None
    if not fast_extractor:
        raise ValueError("KSI_SEM_ALPHA requires KSI_FAST_EXTRACTOR=1")
    return float(alpha)


class KSIFeature2D(BaseFeature2D):
    """pySLAM interface for LCAS/KSI semantic SuperPoint (and matched KSI_SP)."""

    def __init__(
        self,
        num_features: int = 2048,
        do_cuda: bool = True,
        use_semantics: bool = True,
    ):
        self.lock = RLock()
        self.num_features = num_features
        self.use_semantics = bool(use_semantics)
        use_cuda = torch.cuda.is_available() and do_cuda
        self.device = torch.device("cuda" if use_cuda else "cpu")

        yolo_dev_env = os.environ.get("KSI_YOLO_DEVICE", "").strip()
        self.yolo_device = yolo_dev_env if yolo_dev_env else str(self.device)
        self.fast_extractor = os.environ.get("KSI_FAST_EXTRACTOR", "1") != "0"
        self.sem_alpha = ksi_sem_alpha_from_env(self.fast_extractor)

        self.keypoint_size = 20.0
        # Default [0, 4] = building + trunk, matching upstream LCAS/KSI scripts.
        cls_env = os.environ.get("KSI_YOLO_CLASSES", "").strip()
        if cls_env:
            if cls_env.lower() == "all":
                self.yolo_classes: list[int] | None = None
            else:
                self.yolo_classes = [
                    int(c) for c in cls_env.replace(" ", "").split(",") if c != ""
                ]
        else:
            self.yolo_classes = list(DEFAULT_FUSION_CLASSES)

        self.yolo_conf = float(os.environ.get("KSI_YOLO_CONF", "0.2"))
        # Off by default: upstream LCAS/KSI does not mask dynamic classes; enabling it for KSI arms only confounds the comparison.
        self.filter_dynamic = os.environ.get("KSI_FILTER_DYNAMIC", "0").lower() in ("1", "true", "yes", "on")
        self.use_sem_weight = (
            self.use_semantics
            and bool(os.environ.get("KSI_SEM_WEIGHT"))
            and semantic_weight is not None
        )

        self.frame = None
        self.kps: list[cv2.KeyPoint] = []
        self.des: np.ndarray | None = None
        self.last_scores = np.zeros((0,), dtype=np.float32)
        self.last_des_sp = np.zeros((0, 256), dtype=np.float32)
        self.last_sem_indexes = np.zeros((0,), dtype=np.int32)
        self.last_sem_labels = np.zeros((0,), dtype=np.int32)
        self.last_sem_classes = np.zeros((0,), dtype=np.int32)
        self.last_sem_confs = np.zeros((0,), dtype=np.float32)
        self.last_kps_sem: np.ndarray | None = None
        self.last_sem_weight: np.ndarray | None = None
        self._warned_grayscale = False

        self.ksi_root = _resolve_ksi_root()
        self._load_models()

    def _load_models(self) -> None:
        def _init(root: str) -> None:
            from models.superpoint import SuperPoint

            sp_cfg = ksi_superpoint_config(self.num_features)
            self.extractor = SuperPoint(sp_cfg).eval().to(self.device)
            self.extractor.device = self.device
            self.yolo = None
            if self.use_semantics:
                from ultralytics import YOLO

                yolo_path = os.path.join(root, "models/weights/yolo.pt")
                self.yolo = YOLO(yolo_path)
                try:
                    self.yolo.to(self.yolo_device)
                except Exception as exc:
                    Printer.orange(
                        f"KSIFeature2D: YOLO .to({self.yolo_device}) failed ({exc}); using CPU"
                    )
                    self.yolo.to("cpu")
            Printer.green(
                f"KSIFeature2D ready (semantics={self.use_semantics}, "
                f"device={self.device}, yolo_device={self.yolo_device}, "
                f"classes={self.yolo_classes})"
            )

        load_in_ksi_context(self.device, _init, self.ksi_root)

    def _compute_masks(
        self, frame_bgr: np.ndarray, height: int, width: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run YOLOv9 and split static fusion masks from dynamic-object masks."""
        empty_m = np.zeros((0, height, width), dtype=np.uint8)
        empty_i = np.zeros((0,), dtype=np.int32)
        empty_f = np.zeros((0,), dtype=np.float32)

        if self.yolo is None:
            return empty_m, empty_i, empty_f, empty_m, empty_i, empty_f

        query_classes = self.yolo_classes
        legacy_faulty = os.environ.get("KSI_LEGACY_FAULTY", "0") == "1"
        if (self.filter_dynamic or self.use_sem_weight) and not legacy_faulty and query_classes is not None:
            query_classes = sorted(set(query_classes) | DYNAMIC_CLASSES)

        yolo_img = cv2.resize(frame_bgr, (640, 640))
        result = self.yolo.predict(
            yolo_img, conf=self.yolo_conf, classes=query_classes, verbose=False
        )
        if result[0].masks is None:
            return empty_m, empty_i, empty_f, empty_m, empty_i, empty_f

        raw_masks = np.asarray(result[0].masks.data.cpu())
        try:
            classes = result[0].boxes.cls.cpu().numpy().astype(np.int32)
            confs = result[0].boxes.conf.cpu().numpy().astype(np.float32)
        except Exception:
            classes = np.zeros((raw_masks.shape[0],), dtype=np.int32)
            confs = np.ones((raw_masks.shape[0],), dtype=np.float32)

        if len(classes) != raw_masks.shape[0]:
            classes = np.zeros((raw_masks.shape[0],), dtype=np.int32)
            confs = np.ones((raw_masks.shape[0],), dtype=np.float32)

        resized = np.zeros((raw_masks.shape[0], height, width), dtype=np.uint8)
        for i in range(raw_masks.shape[0]):
            m = cv2.resize(raw_masks[i], (width, height), interpolation=cv2.INTER_NEAREST)
            resized[i] = (m > 0).astype(np.uint8) * 255

        if self.yolo_classes is None:
            is_static = ~np.isin(classes, list(DYNAMIC_CLASSES))
        else:
            is_static = np.isin(classes, self.yolo_classes)
        is_dyn = np.isin(classes, list(DYNAMIC_CLASSES))

        return (
            resized[is_static],
            classes[is_static],
            confs[is_static],
            resized[is_dyn],
            classes[is_dyn],
            confs[is_dyn],
        )

    def _run_superpoint_backbone(
        self, gray: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
        """Run SuperPoint convolutions + keypoint/descriptor sampling once."""
        from models.superpoint import remove_borders, sample_descriptors, simple_nms, top_k_keypoints

        tensor = torch.from_numpy(gray / 255.0).float()[None, None].to(self.device)
        sp = self.extractor
        with torch.no_grad():
            x = sp.relu(sp.conv1a(tensor))
            x = sp.relu(sp.conv1b(x))
            x = sp.pool(x)
            x = sp.relu(sp.conv2a(x))
            x = sp.relu(sp.conv2b(x))
            x = sp.pool(x)
            x = sp.relu(sp.conv3a(x))
            x = sp.relu(sp.conv3b(x))
            x = sp.pool(x)
            x = sp.relu(sp.conv4a(x))
            x = sp.relu(sp.conv4b(x))

            c_pa = sp.relu(sp.convPa(x))
            scores_map = sp.convPb(c_pa)
            scores_map = F.softmax(scores_map, 1)[:, :-1]
            b, _, h, w = scores_map.shape
            scores_map = scores_map.permute(0, 2, 3, 1).reshape(b, h, w, 8, 8)
            scores_map = scores_map.permute(0, 1, 3, 2, 4).reshape(b, h * 8, w * 8)
            scores_map = simple_nms(scores_map, sp.config["nms_radius"])

            kps = [torch.nonzero(s > sp.config["keypoint_threshold"]) for s in scores_map]
            sc = [s[tuple(k.t())] for s, k in zip(scores_map, kps)]
            kps, sc = list(
                zip(
                    *[
                        remove_borders(k, s, sp.config["remove_borders"], h * 8, w * 8)
                        for k, s in zip(kps, sc)
                    ]
                )
            )
            if sp.config["max_keypoints"] >= 0:
                kps, sc = list(
                    zip(
                        *[
                            top_k_keypoints(k, s, sp.config["max_keypoints"])
                            for k, s in zip(kps, sc)
                        ]
                    )
                )
            kps = [torch.flip(k, [1]).float() for k in kps]

            c_da = sp.relu(sp.convDa(x))
            dense_desc = sp.convDb(c_da)
            dense_desc = F.normalize(dense_desc, p=2, dim=1)
            sampled = sample_descriptors(kps[0][None], dense_desc[0][None], 8)[0]  # (256, N)

        pts_xy = kps[0].detach().cpu().numpy().astype(np.float32)
        scores = sc[0].detach().cpu().numpy().astype(np.float32)
        desc_nd = sampled.T.contiguous()  # (N, 256)
        return pts_xy, scores, desc_nd

    def detectAndCompute(self, frame: np.ndarray, mask=None):  # mask is pySLAM ROI
        with self.lock:
            self.frame = frame
            if frame.ndim == 2:
                if self.use_semantics and not self._warned_grayscale:
                    Printer.orange(
                        "WARNING: KSIFeature2D received 2D grayscale image; "
                        "check FeatureManager.need_color_image=True"
                    )
                    self._warned_grayscale = True
                gray = frame
                bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            else:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                bgr = frame
            height, width = gray.shape[:2]

            if not self.use_semantics:
                pts_xy, scores, desc_nd = self._run_superpoint_backbone(gray)
                des = np.ascontiguousarray(desc_nd.detach().cpu().numpy().astype(np.float32))
                des_sp = des
                sem_indexes = np.full((len(pts_xy),), -1, dtype=np.int32)
                sem_classes = np.full((len(pts_xy),), -1, dtype=np.int32)
                sem_confs = np.zeros((len(pts_xy),), dtype=np.float32)
                kps_sem = None
                self.last_sem_weight = None
            else:
                legacy_faulty = os.environ.get("KSI_LEGACY_FAULTY", "0") == "1"
                yolo_bgr = (
                    cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                    if legacy_faulty and frame.ndim != 2
                    else bgr
                )
                static_m, static_cls, static_conf, dyn_m, dyn_cls, dyn_conf = (
                    self._compute_masks(yolo_bgr, height, width)
                )
                filter_dyn = self.filter_dynamic and not legacy_faulty
                if self.fast_extractor:
                    pts_xy, scores, desc_nd = self._run_superpoint_backbone(gray)
                    keep = _dynamic_keep_mask(dyn_m, pts_xy, filter_dyn)
                    if keep is not None:
                        pts_xy = pts_xy[keep].reshape(-1, 2)
                        scores = scores[keep]
                        desc_nd = desc_nd[torch.from_numpy(keep).to(desc_nd.device)]
                    des_sp = np.ascontiguousarray(desc_nd.detach().cpu().numpy().astype(np.float32))
                    sem_indexes = assign_nearest_masks_exact(static_m, pts_xy, max_dist=2.0).astype(
                        np.int32
                    )
                    des = fuse_ksi_descriptors_batched(
                        desc_nd, static_m, sem_indexes, self.extractor.semenc, self.device,
                        sem_alpha=self.sem_alpha,
                    )
                else:
                    tensor = torch.from_numpy(gray / 255.0).float()[None, None].to(self.device)
                    masks_arg = static_m if static_m.shape[0] > 0 else None
                    with torch.no_grad():
                        out = self.extractor({"image": tensor}, masks_arg)
                        out_raw = (
                            self.extractor({"image": tensor}, None)
                            if masks_arg is not None
                            else out
                        )
                    pts_xy = out["keypoints"][0].detach().cpu().numpy().astype(np.float32).reshape(-1, 2)
                    scores = out["scores"][0].detach().cpu().numpy().astype(np.float32).reshape(-1)
                    if len(pts_xy) > 0:
                        des = np.ascontiguousarray(
                            out["descriptors"][0].detach().cpu().numpy().T, dtype=np.float32
                        )
                        des_sp = np.ascontiguousarray(
                            out_raw["descriptors"][0].detach().cpu().numpy().T, dtype=np.float32
                        )
                    else:
                        des = np.zeros((0, 256), dtype=np.float32)
                        des_sp = np.zeros((0, 256), dtype=np.float32)
                    sem_indexes = out["indexes"][0].detach().cpu().numpy().astype(np.int32).reshape(-1)
                    keep = _dynamic_keep_mask(dyn_m, pts_xy, filter_dyn)
                    if keep is not None:
                        pts_xy = pts_xy[keep].reshape(-1, 2)
                        scores = scores[keep]
                        des = np.ascontiguousarray(des[keep], dtype=np.float32)
                        des_sp = np.ascontiguousarray(des_sp[keep], dtype=np.float32)
                        sem_indexes = sem_indexes[keep]

                sem_classes = np.where(
                    sem_indexes >= 0,
                    static_cls[np.clip(sem_indexes, 0, max(0, len(static_cls) - 1))]
                    if len(static_cls) > 0
                    else -1,
                    -1,
                ).astype(np.int32)
                sem_confs = np.where(
                    sem_indexes >= 0,
                    static_conf[np.clip(sem_indexes, 0, max(0, len(static_conf) - 1))]
                    if len(static_conf) > 0
                    else 0.0,
                    0.0,
                ).astype(np.float32)

                self.last_sem_weight = None
                if self.use_sem_weight and len(pts_xy) > 0:
                    all_m = (
                        np.concatenate([static_m, dyn_m], axis=0)
                        if (len(static_m) + len(dyn_m)) > 0
                        else np.zeros((0, height, width), dtype=np.uint8)
                    )
                    all_cls = np.concatenate([static_cls, dyn_cls])
                    all_conf = np.concatenate([static_conf, dyn_conf])
                    n_trunk = int(np.count_nonzero(all_cls == 4)) if len(all_cls) else 0
                    w = np.ones((len(pts_xy),), dtype=np.float32)
                    if len(all_m) > 0:
                        xs = np.clip(pts_xy[:, 0].astype(int), 0, width - 1)
                        ys = np.clip(pts_xy[:, 1].astype(int), 0, height - 1)
                        cover = all_m[:, ys, xs] > 0
                        for j in range(len(pts_xy)):
                            inst = np.nonzero(cover[:, j])[0]
                            if inst.size == 0:
                                continue
                            best = inst[int(np.argmax(all_conf[inst]))]
                            w[j] = float(
                                semantic_weight(
                                    int(all_cls[best]), float(all_conf[best]), 1.0, n_trunk
                                )
                            )
                            if int(all_cls[best]) in DYNAMIC_CLASSES:
                                sem_classes[j] = int(all_cls[best])
                    self.last_sem_weight = w

                if legacy_faulty:
                    kps_sem = None
                elif len(pts_xy) > 0:
                    kps_sem = np.ascontiguousarray(
                        np.column_stack(
                            [
                                sem_classes.astype(np.float32),
                                sem_confs.astype(np.float32),
                                np.ones((len(pts_xy),), dtype=np.float32),
                            ]
                        ),
                        dtype=np.float32,
                    )
                else:
                    kps_sem = np.zeros((0, 3), dtype=np.float32)

            self.last_scores = np.ascontiguousarray(scores, dtype=np.float32)
            self.last_des_sp = np.ascontiguousarray(des_sp, dtype=np.float32)
            self.last_sem_indexes = np.ascontiguousarray(sem_indexes, dtype=np.int32)
            self.last_sem_classes = np.ascontiguousarray(sem_classes, dtype=np.int32)
            self.last_sem_confs = np.ascontiguousarray(sem_confs, dtype=np.float32)
            self.last_kps_sem = kps_sem
            self.last_sem_labels = (self.last_sem_indexes >= 0).astype(np.int32)
            self.kps = convert_ksi_to_keypoints(
                pts_xy,
                self.last_scores,
                sem_indexes=self.last_sem_indexes,
                size=self.keypoint_size,
            )
            self.des = des
            if kVerbose:
                print(
                    f"detector: {'KSI' if self.use_semantics else 'KSI_SP'}, "
                    f"#features: {len(self.kps)}, des: {des.shape}, frame res: {gray.shape[:2]}"
                )
            return self.kps, self.des

    def detect(self, frame: np.ndarray, mask=None):
        with self.lock:
            self.detectAndCompute(frame, mask=mask)
            return self.kps

    def compute(self, frame: np.ndarray, kps=None, mask=None):
        with self.lock:
            if self.frame is not frame:
                Printer.orange(
                    "WARNING: KSI is recomputing both kps and des on last input frame",
                    frame.shape,
                )
                self.detectAndCompute(frame, mask=mask)
            return self.kps, self.des
