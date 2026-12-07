import numpy as np
import pytest
from skimage.morphology import dilation, disk

from vessels.evaluation import cldice, dice, evaluate, skeleton_coverage, vessel_widths


def synthetic_vessels():
    """Two 3-px-wide crossing vessels on a 128 x 128 image."""
    gt = np.zeros((128, 128), dtype=bool)
    gt[20:110, 63:66] = True
    gt[40:43, 10:120] = True
    return gt


def test_perfect_segmentation_scores_one():
    gt = synthetic_vessels()
    assert evaluate(gt, gt) == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "dice": 1.0}


def test_empty_segmentation_scores_zero_without_error():
    gt = synthetic_vessels()
    scores = evaluate(np.zeros_like(gt), gt)
    assert scores["precision"] == scores["recall"] == scores["f1"] == scores["dice"] == 0.0


def test_skeleton_scores_ignore_thickening_but_dice_does_not():
    # Documents a limit of the course metric: a much too thick segmentation
    # keeps a perfect skeleton recall and precision; only Dice drops.
    gt = synthetic_vessels()
    thick = dilation(gt, disk(4))
    scores = evaluate(thick, gt)
    assert scores["recall"] == 1.0
    assert scores["precision"] > 0.9
    assert scores["dice"] < 0.6


def test_dice_of_disjoint_masks_is_zero():
    a = np.zeros((10, 10), dtype=bool)
    b = a.copy()
    a[:5] = True
    b[5:] = True
    assert dice(a, b) == 0.0


def test_skeleton_coverage_and_cldice():
    gt = synthetic_vessels()
    assert skeleton_coverage(gt, gt) == 1.0
    assert cldice(gt, gt) == 1.0
    assert skeleton_coverage(np.zeros_like(gt), gt) == 0.0
    assert cldice(np.zeros_like(gt), gt) == 0.0
    assert skeleton_coverage(gt, np.zeros_like(gt)) == 0.0
    assert dice(np.zeros_like(gt), np.zeros_like(gt)) == 1.0

    half = gt.copy()
    half[65:, :] = False
    cov = skeleton_coverage(half, gt)
    assert 0.5 < cov < 1.0
    assert 0.5 < cldice(half, gt) < 1.0


@pytest.mark.parametrize("width", [1, 2, 3, 4, 5, 6])
def test_vessel_widths_exact_on_odd_and_even_bars(width):
    vertical = np.zeros((40, 40), dtype=bool)
    vertical[4:36, 15:15 + width] = True
    w_v = vessel_widths(vertical)
    assert np.isclose(np.median(w_v), float(width))

    horizontal = vertical.T
    w_h = vessel_widths(horizontal)
    assert np.isclose(np.median(w_h), float(width))


def test_vessel_widths_on_diagonals():
    diag8 = np.eye(32, dtype=bool)
    assert np.allclose(vessel_widths(diag8)[2:-2], 1.0)

    stair4 = np.eye(32, dtype=bool) | np.eye(32, k=1, dtype=bool)
    assert np.isclose(np.median(vessel_widths(stair4)), np.sqrt(2), atol=1e-6)
