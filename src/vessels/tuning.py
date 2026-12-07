"""Grid search of the pipeline and reference parameters on a set of images.

Shared by scripts/ablation.py (tune/test split) and scripts/cv_pipeline.py
(leave-one-out cross-validation), so that both apply exactly the same rule.
"""

import itertools
from dataclasses import replace

import numpy as np
import pandas as pd
from skimage.morphology import skeletonize

from vessels.baselines import frangi_response, threshold_segmentation
from vessels.data import fov_mask, load_ground_truth, load_image
from vessels.evaluation import evaluate, f1_score, skeleton_coverage
from vessels.morphology import area_opening
from vessels.pipeline import Params, binarize, combine_scales, denoise, single_scale_response
from vessels.thresholding import rank_threshold

FOV_MARGIN = 3
SUPPORTED_METRICS = ("f1", "covered_f1")

MEDIAN_SIZES = [3, 5]
LINE_LENGTHS = [11, 15, 21]
SINGLE_RADII = [(3,), (4,), (5,), (7,)]
MULTI_RADII = [(2, 4), (2, 3, 4), (2, 4, 6), (2, 3, 4, 5)]
KEPT_FRACTIONS = [round(f, 2) for f in np.arange(0.05, 0.205, 0.01)]
FRANGI_KEPT_FRACTIONS = [round(f, 2) for f in np.arange(0.03, 0.205, 0.01)]
SEED_FRACTIONS = [round(f, 2) for f in np.arange(0.03, 0.105, 0.01)]
MIN_AREAS = [20, 30, 50, 80, 120]
THRESHOLDS_T = list(range(40, 145, 5))

# Extended grids for v2 campaigns (remove boundary hits observed in v1 ablation).
MEDIAN_SIZES_EXTENDED = [3, 5, 7]
LINE_LENGTHS_EXTENDED = [11, 15, 21, 27]
MULTI_RADII_EXTENDED = [
    (2, 4), (2, 3, 4), (2, 4, 6), (2, 3, 4, 5), (1, 2, 3, 4, 5), (2, 3, 4, 5, 6),
]
SEED_FRACTIONS_EXTENDED = [round(f, 2) for f in np.arange(0.03, 0.165, 0.01)]

BARE = Params(fov_margin=FOV_MARGIN, median_size=None, tophat_radii=(5,), line_length=None,
              seed_fraction=None, min_area=0)


def describe(p):
    parts = [f"median {p.median_size}"] if p.median_size else []
    parts.append("r = " + ", ".join(map(str, p.tophat_radii)))
    if p.line_length:
        parts.append(f"L = {p.line_length}")
    parts.append(f"kept {p.kept_fraction:.2f}")
    if p.seed_fraction is not None:
        parts.append(f"seeds {p.seed_fraction:.2f}")
    if p.min_area:
        parts.append(f"area ≥ {p.min_area}")
    return ", ".join(parts)


def product(grid):
    return [dict(zip(grid, values)) for values in itertools.product(*grid.values())]


def response_grid(params, extended_grid=False):
    multi = MULTI_RADII_EXTENDED if extended_grid else MULTI_RADII
    grid = {"tophat_radii": multi if len(params.tophat_radii) > 1 else SINGLE_RADII}
    if params.median_size:
        grid["median_size"] = MEDIAN_SIZES_EXTENDED if extended_grid else MEDIAN_SIZES
    if params.line_length:
        grid["line_length"] = LINE_LENGTHS_EXTENDED if extended_grid else LINE_LENGTHS
    return grid


def threshold_candidates(params, extended_grid=False):
    """(kept_fraction, seed_fraction) pairs and area values to search for ``params``."""
    seed_grid = SEED_FRACTIONS_EXTENDED if extended_grid else SEED_FRACTIONS
    seeds = seed_grid if params.seed_fraction is not None else [None]
    pairs = [(k, s) for k in KEPT_FRACTIONS for s in seeds if s is None or s <= k]
    return pairs, MIN_AREAS if params.min_area else [0]


class Data:
    def __init__(self, ids, cache=None, margin=FOV_MARGIN):
        self.ids = tuple(ids)
        self.images = {i: load_image(i) for i in self.ids}
        self.gts = {i: load_ground_truth(i) for i in self.ids}
        self.gt_skeletons = {i: skeletonize(g) for i, g in self.gts.items()}
        self.mask = fov_mask(self.images[self.ids[0]].shape, margin)
        self.masks = {i: self.mask for i in self.ids}
        self._singles = {} if cache is None else cache
        self._denoised = {}

    @classmethod
    def from_samples(cls, samples, cache=None):
        """Build a ``Data`` container from in-memory ``DatasetSample`` objects."""
        obj = cls.__new__(cls)
        obj.ids = tuple(s.image_id for s in samples)
        obj.images = {s.image_id: s.image for s in samples}
        obj.gts = {s.image_id: s.ground_truth for s in samples}
        obj.gt_skeletons = {s.image_id: skeletonize(s.ground_truth) for s in samples}
        obj.masks = {s.image_id: s.fov for s in samples}
        obj.mask = samples[0].fov
        obj._singles = {} if cache is None else cache
        obj._denoised = {}
        return obj

    def mask_for(self, image_id):
        return self.masks[image_id]

    def response(self, i, params):
        """Same as vessel_response, with the single-scale responses cached."""
        singles = []
        for radius in params.tophat_radii:
            key = (i, params.median_size, radius, params.line_length)
            if key not in self._singles:
                d_key = (i, params.median_size)
                if d_key not in self._denoised:
                    self._denoised[d_key] = denoise(self.images[i], params.median_size)
                self._singles[key] = single_scale_response(self._denoised[d_key], radius, params.line_length)
            singles.append(self._singles[key])
        return combine_scales(singles, self.mask_for(i))

    def clear_cache(self):
        self._singles.clear()
        self._denoised.clear()

    def scores(self, segmentations, include_covered=False):
        rows = []
        for i in self.ids:
            row = evaluate(segmentations[i], self.gts[i], self.gt_skeletons[i])
            if include_covered:
                cov = skeleton_coverage(segmentations[i], self.gts[i], self.gt_skeletons[i])
                row["covered_recall"] = cov
                row["covered_f1"] = f1_score(row["precision"], cov)
            rows.append(row)
        return pd.DataFrame(rows, index=self.ids)


def precompute_single_scales(images, extended_grid=False):
    """Precompute every single-scale response once, for sharing across CV folds."""
    medians = MEDIAN_SIZES_EXTENDED if extended_grid else MEDIAN_SIZES
    lengths = LINE_LENGTHS_EXTENDED if extended_grid else LINE_LENGTHS
    multi = MULTI_RADII_EXTENDED if extended_grid else MULTI_RADII
    radii = sorted({r for group in multi for r in group})
    cache = {}
    for image_id, image in images.items():
        for m in medians:
            denoised = denoise(image, m)
            for r in radii:
                for length in lengths:
                    cache[(image_id, m, r, length)] = single_scale_response(denoised, r, length)
    return cache


def _validate_metric(metric):
    if metric not in SUPPORTED_METRICS:
        raise ValueError(f"Unknown metric {metric!r}; expected one of {SUPPORTED_METRICS}")


def _mean_metric(data, segs, metric):
    return data.scores(segs, include_covered=(metric == "covered_f1"))[metric].mean()


def search_pipeline(data, base, grid, metric="f1", extended_grid=False):
    """Best Params on ``data`` among ``base`` updated with every grid combination.

    Preserves ``data``'s single-scale response cache across calls instead of
    discarding it, avoiding repeated morphological openings during ablation and CV.
    """
    _validate_metric(metric)
    best, best_score = None, -1.0
    for change in product(grid):
        params = replace(base, **change)
        responses = {i: data.response(i, params) for i in data.ids}
        pairs, areas = threshold_candidates(params, extended_grid=extended_grid)
        for kept, seed in pairs:
            p = replace(params, kept_fraction=kept, seed_fraction=seed, min_area=0)
            unfiltered = {i: binarize(responses[i], data.mask_for(i), p) for i in data.ids}
            for area in areas:
                segs = {i: area_opening(s, area) if area else s for i, s in unfiltered.items()}
                val = _mean_metric(data, segs, metric)
                if val > best_score:
                    best, best_score = replace(p, min_area=area), val
    return best


def search_reference(data, response, segment, grid, metric="f1"):
    _validate_metric(metric)
    responses = {i: response(data.images[i], data.mask_for(i)) for i in data.ids}
    return max(grid, key=lambda p: _mean_metric(
        data, {i: segment(responses[i], data.mask_for(i), p) for i in data.ids}, metric))


def tune_full_pipeline(data, metric="f1", extended_grid=False):
    """Parameters of the full pipeline chosen on ``data`` by the ablation rule.

    Only the last three cumulative rows of the ablation decide them: the
    multi-scale row re-tunes every response parameter jointly, so the earlier
    rows have no influence, then the hysteresis and area-opening rows re-tune
    the thresholds.
    """
    params = replace(BARE, median_size=3, line_length=15, tophat_radii=(2, 3, 4))
    params = search_pipeline(data, params, response_grid(params, extended_grid=extended_grid),
                             metric=metric, extended_grid=extended_grid)
    params = search_pipeline(data, replace(params, seed_fraction=0.08), {},
                             metric=metric, extended_grid=extended_grid)
    return search_pipeline(data, replace(params, min_area=50), {},
                           metric=metric, extended_grid=extended_grid)


def tune_references(data, metric="f1"):
    """Global threshold T and Frangi kept fraction chosen on ``data``."""
    t = search_reference(data, lambda image, mask: image, threshold_segmentation,
                         THRESHOLDS_T, metric=metric)
    kept = search_reference(data, frangi_response, rank_threshold,
                            FRANGI_KEPT_FRACTIONS, metric=metric)
    return t, kept
