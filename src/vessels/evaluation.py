"""Evaluation metrics and unbiased discrete vessel-width estimation.

``skeleton_scores`` reproduces the evaluation function of the course script
(ENSTA CSC 4MI06 / MI206, projet 3). It compares centrelines rather than areas:

- precision: share of the predicted skeleton lying inside annotated vessels
  (the "topology precision" of clDice, Shit et al., 2021);
- recall (course): ``TP / (TP + FN)`` with ``TP`` counted on the *predicted*
  skeleton inside the annotation and ``FN`` counted on the *annotated* skeleton
  outside the prediction. Because ``TP`` and ``FN`` come from two different
  skeletons, this recall grows with the length of the predicted skeleton; use
  ``skeleton_coverage`` for the true share of the annotated skeleton covered
  ("topology sensitivity" of clDice).

Working on skeletons gives a thin capillary the same weight per unit length
as a large vessel, and makes the score insensitive to the imprecise vessel
borders of manual annotations. The flip side is that it barely penalises a
segmentation that is too thick, so the pixel-wise Dice is reported as well.
"""

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

# Shared width classes (in pixels) for error analysis and cross-validation.
WIDTH_EDGES = (0.0, 1.5, 2.5, 3.5, 4.5, np.inf)
WIDTH_LABELS = ("1 px", "2 px", "3 px", "4 px", "≥ 5 px")
THIN_WIDTH = 2.5  # widths of 1 and 2 px


def skeleton_scores(segmentation, ground_truth, gt_skeleton=None):
    """Precision and course recall ``TP / (TP + FN)`` (TP on predicted, FN on GT skeleton).

    ``gt_skeleton`` can be passed to avoid recomputing it in parameter searches.
    """
    seg_skel = skeletonize(segmentation)
    gt_skel = skeletonize(ground_truth) if gt_skeleton is None else gt_skeleton
    tp = np.sum(seg_skel & ground_truth)
    fp = np.sum(seg_skel & ~ground_truth)
    fn = np.sum(gt_skel & ~segmentation)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return float(precision), float(recall)


def skeleton_coverage(segmentation, ground_truth, gt_skeleton=None):
    """Share of the annotated skeleton inside the segmentation.

    Unlike the course recall, it does not depend on the length of the predicted
    skeleton; it is the "topology sensitivity" of clDice (Shit et al., 2021).
    """
    gt_skel = skeletonize(ground_truth) if gt_skeleton is None else gt_skeleton
    return float((gt_skel & segmentation).sum() / gt_skel.sum()) if gt_skel.any() else 0.0


def f1_score(precision, recall):
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def cldice(segmentation, ground_truth, gt_skeleton=None):
    """Harmonic mean of topology precision and topology sensitivity (Shit et al., 2021)."""
    gt_skel = skeletonize(ground_truth) if gt_skeleton is None else gt_skeleton
    precision, _ = skeleton_scores(segmentation, ground_truth, gt_skel)
    coverage = skeleton_coverage(segmentation, ground_truth, gt_skel)
    return f1_score(precision, coverage)


def dice(segmentation, ground_truth):
    """Pixel-wise overlap, sensitive to vessel width unlike the skeleton scores."""
    total = segmentation.sum() + ground_truth.sum()
    return float(2 * np.sum(segmentation & ground_truth) / total) if total else 1.0


def evaluate(segmentation, ground_truth, gt_skeleton=None):
    precision, recall = skeleton_scores(segmentation, ground_truth, gt_skeleton)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1_score(precision, recall),
        "dice": dice(segmentation, ground_truth),
    }


def vessel_width_map(ground_truth):
    """Local vessel width (pixels) without even/odd grid-parity bias.

    Computing ``2 * edt(gt) - 1`` on the native pixel grid underestimates every
    axis-aligned vessel of even width ``2k`` as ``2k - 1`` (a 2 px bar has
    ``edt == 1`` everywhere, so it is classed as 1 px). Upsampling ``gt`` by 2x
    with nearest-neighbour copies and taking the maximum Euclidean distance
    within each 2x2 subpixel cell yields ``w`` exactly for *all* odd and even
    axis-aligned widths ``w``, ``1.0`` on an 8-connected 1 px diagonal, and
    ``sqrt(2)`` on a 4-connected diagonal staircase.
    """
    gt = np.asarray(ground_truth, dtype=bool)
    up = np.repeat(np.repeat(gt, 2, axis=0), 2, axis=1)
    edt = ndi.distance_transform_edt(up)
    return edt.reshape(gt.shape[0], 2, gt.shape[1], 2).max(axis=(1, 3))


def vessel_widths(ground_truth, gt_skeleton=None):
    """Estimated vessel width (pixels) at each pixel of the annotated skeleton."""
    gt_skel = skeletonize(ground_truth) if gt_skeleton is None else gt_skeleton
    return vessel_width_map(ground_truth)[gt_skel]
