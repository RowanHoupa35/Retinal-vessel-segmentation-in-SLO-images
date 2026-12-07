"""Rank-based thresholds of a vessel response.

Thresholds are expressed as the fraction of field-of-view pixels kept,
because the responses have no fixed scale across images.
"""

import numpy as np
from scipy import ndimage as ndi

from vessels.morphology import EIGHT_CONNECTED

# Shared probability threshold for the U-Net, kept here so analysis and figure
# scripts do not have to import PyTorch.
UNET_THRESHOLD = 0.5


def rank_threshold(response, mask, fraction):
    """Keep the ``fraction`` of field-of-view pixels with the highest response."""
    threshold = np.quantile(response[mask], 1 - fraction)
    return mask & (response > threshold)


def reconstruct_by_labelling(candidates, seeds):
    """Binary geodesic reconstruction by dilation via connected-component labelling.

    Keeps exactly the 8-connected components of ``candidates`` that contain at
    least one seed pixel. Much faster than ``skimage.morphology.reconstruction``
    (measured in results/analysis/runtime.csv).
    """
    labels, n = ndi.label(candidates, structure=EIGHT_CONNECTED)
    keep = np.zeros(n + 1, dtype=bool)
    keep[labels[seeds]] = True
    keep[0] = False
    return keep[labels]


def hysteresis(response, mask, kept_fraction, seed_fraction):
    """Hysteresis threshold as a geodesic reconstruction.

    Seeds are the top ``seed_fraction`` pixels; the candidates, the top
    ``kept_fraction``, are kept only if they are connected to a seed. Faint
    capillaries attached to the network survive, isolated noise does not.
    """
    if seed_fraction > kept_fraction:
        raise ValueError("seed_fraction must not exceed kept_fraction")
    low_thr, high_thr = np.quantile(response[mask], [1 - kept_fraction, 1 - seed_fraction])
    candidates = mask & (response > low_thr)
    seeds = mask & (response > high_thr)
    return reconstruct_by_labelling(candidates, seeds)
