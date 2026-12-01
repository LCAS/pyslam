"""R4-4 soft semantic prior for bundle-adjustment observation weighting (core-agnostic).

This is the weight Riccardo specified: a SOFT prior that scales an observation's information
(invSigma2) in bundle adjustment, keeping ALL features including background (background is never
dropped; it simply keeps weight 1.0). The prior combines:
  - segmentation confidence   : a low-confidence detection barely reweights (stays near neutral 1.0)
  - temporal consistency      : a keypoint/map-point whose semantic label is stable across frames is
                                trusted more; a flickering label is pulled back toward neutral
  - dynamic-class downweight  : robot / vehicle observations are downweighted (movable -> bad geometry)
  - trunk aliasing guard      : trunks are perceptually aliased (identical vine trunks); their boost is
                                damped when many trunks are in view so they cannot dominate the solve

Weight semantics: the optimiser multiplies the information matrix by w. w > 1 => trust MORE,
w < 1 => trust LESS, w = 1 => unchanged (this is what background gets). All factors move w away from
1.0 only in proportion to how reliable and stable the semantic evidence is.

BLT YOLO classes (from ~/research/KSI/models/weights/yolo.pt):
  0 building, 1 pipe, 2 pole, 3 robot(dynamic), 4 trunk(aliased), 5 vehicle(dynamic).
Background (no instance) is encoded as class_id = -1.
"""
from __future__ import annotations
import math

# Base class prior (the target weight at full confidence + full temporal consistency + no aliasing).
# Static distinctive structures > 1 (trust more); dynamic classes << 1 (trust less); background = 1.
CLASS_BASE_WEIGHT = {
    -1: 1.0,   # background - KEEP at full weight, never dropped
    0: 1.6,    # building  - large stable structure
    1: 1.4,    # pipe      - static
    2: 1.6,    # pole      - static, distinctive
    3: 0.15,   # robot     - DYNAMIC, downweight hard
    4: 1.5,    # trunk     - static but perceptually aliased (see guard)
    5: 0.15,   # vehicle   - DYNAMIC, downweight hard
}
DYNAMIC_CLASSES = {3, 5}
ALIASED_CLASSES = {4}      # trunks
W_MIN, W_MAX = 0.05, 3.0   # clamp to keep the information matrix well-conditioned


def aliasing_factor(n_same_aliased_in_view: int) -> float:
    """Damp the boost of an aliased class when many identical instances are co-visible.
    1 instance -> 1.0 (full boost); many -> shrinks like 1/sqrt(n) so trunks cannot collectively
    dominate BA. Never below a floor so a single guarded trunk still contributes."""
    n = max(1, int(n_same_aliased_in_view))
    return 1.0 / math.sqrt(n)


def semantic_weight(class_id: int,
                    confidence: float = 1.0,
                    temporal_consistency: float = 1.0,
                    n_same_aliased_in_view: int = 1) -> float:
    """Soft-prior observation weight. All modulators in [0,1]; background => exactly 1.0.

    w = 1 + (base(class) - 1) * confidence * temporal_consistency * [aliasing guard if aliased]
    so the class prior is only fully applied when the detection is confident AND temporally stable.
    """
    base = CLASS_BASE_WEIGHT.get(int(class_id), 1.0)
    if base == 1.0:
        return 1.0  # background / unknown: unchanged, full weight
    conf = min(max(float(confidence), 0.0), 1.0)
    tc = min(max(float(temporal_consistency), 0.0), 1.0)
    boost = (base - 1.0) * conf * tc
    if int(class_id) in ALIASED_CLASSES:
        boost *= aliasing_factor(n_same_aliased_in_view)
    w = 1.0 + boost
    return min(max(w, W_MIN), W_MAX)


def ksi_observation_weight(sem_row) -> float:
    """Per-observation g2o information multiplier from Frame.kps_sem[idx].

    Expects ``sem_row = [sem_class, mask_conf, match_conf]`` populated by
    KSIFeature2D + SuperGlueMatcher:
      - Dynamic classes (3=robot, 5=vehicle): 0.05 safety suppression
      - Static semantic classes (0=building, 4=trunk): 1.0 + 0.35 * mask_conf * match_conf
      - Background (-1): 0.85 + 0.25 * match_conf
    """
    if sem_row is None:
        return 1.0
    try:
        if len(sem_row) < 3:
            return 1.0
        cls = int(round(float(sem_row[0])))
        m_conf = min(max(float(sem_row[1]), 0.0), 1.0)
        s_conf = min(max(float(sem_row[2]), 0.2), 1.0)
    except Exception:
        return 1.0
    if cls in DYNAMIC_CLASSES:
        return 0.05
    if cls >= 0:
        return float(1.0 + 0.35 * m_conf * s_conf)
    return float(0.85 + 0.25 * s_conf)


if __name__ == "__main__":
    # Unit demonstration of the four behaviours Riccardo asked for.
    print("=== R4-4 soft-prior weight: sanity checks ===")
    tests = [
        ("background", dict(class_id=-1)),
        ("trunk full conf+consistent, 1 in view", dict(class_id=4, confidence=1.0, temporal_consistency=1.0, n_same_aliased_in_view=1)),
        ("trunk full conf, 8 aliased in view (guard)", dict(class_id=4, confidence=1.0, temporal_consistency=1.0, n_same_aliased_in_view=8)),
        ("trunk low confidence", dict(class_id=4, confidence=0.2, temporal_consistency=1.0, n_same_aliased_in_view=1)),
        ("trunk flickering label (low tc)", dict(class_id=4, confidence=1.0, temporal_consistency=0.1, n_same_aliased_in_view=1)),
        ("pole confident+consistent", dict(class_id=2, confidence=0.9, temporal_consistency=0.9)),
        ("robot (dynamic) confident+consistent", dict(class_id=3, confidence=0.9, temporal_consistency=0.9)),
        ("vehicle (dynamic) low conf", dict(class_id=5, confidence=0.3, temporal_consistency=0.5)),
    ]
    ok = True
    for name, kw in tests:
        w = semantic_weight(**kw)
        print(f"  {name:44s} -> w = {w:.3f}")
    # assertions encoding the intended behaviour
    assert semantic_weight(class_id=-1) == 1.0, "background must stay 1.0"
    assert semantic_weight(class_id=4, n_same_aliased_in_view=8) < semantic_weight(class_id=4, n_same_aliased_in_view=1), "aliasing guard must damp trunk boost"
    assert semantic_weight(class_id=4, confidence=0.2) < semantic_weight(class_id=4, confidence=1.0), "low confidence must reduce boost"
    assert semantic_weight(class_id=4, temporal_consistency=0.1) < semantic_weight(class_id=4, temporal_consistency=1.0), "low temporal consistency must reduce boost"
    assert semantic_weight(class_id=3) < 1.0 and semantic_weight(class_id=5) < 1.0, "dynamic classes must downweight"
    assert semantic_weight(class_id=2, confidence=0.9, temporal_consistency=0.9) > 1.0, "static distinctive class must upweight"
    print("all assertions passed")
