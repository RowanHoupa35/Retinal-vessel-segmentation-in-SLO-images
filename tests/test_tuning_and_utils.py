import ast
import importlib.util
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pytest

from vessels.baselines import frangi_response, threshold_segmentation
from vessels.data import DatasetSample
from vessels.pipeline import Params
from vessels.reporting import mean_std, to_markdown
from vessels.tuning import (FRANGI_KEPT_FRACTIONS, SEED_FRACTIONS_EXTENDED, Data, describe,
                            response_grid, search_pipeline, search_reference, threshold_candidates)

ROOT = Path(__file__).resolve().parents[1]


def _synthetic_sample(image_id="s1", size=48):
    img = np.full((size, size), 180, dtype=np.uint8)
    gt = np.zeros((size, size), dtype=bool)
    gt[6:size - 6, size // 2 - 1:size // 2 + 2] = True
    img[gt] = 50
    fov = np.ones((size, size), dtype=bool)
    fov[:2, :] = fov[-2:, :] = fov[:, :2] = fov[:, -2:] = False
    return DatasetSample(image_id=image_id, image=img, ground_truth=gt, fov=fov)


def test_baselines_threshold_and_frangi():
    sample = _synthetic_sample()
    seg = threshold_segmentation(sample.image, sample.fov, 100)
    assert seg[sample.ground_truth].all()
    assert not seg[~sample.fov].any()

    resp = frangi_response(sample.image, sample.fov)
    assert resp.shape == sample.image.shape
    assert (resp[~sample.fov] == 0).all()
    assert resp[sample.ground_truth].mean() > resp[sample.fov & ~sample.ground_truth].mean()


def test_reporting_mean_std_and_markdown():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert mean_std([0.8]) == "0.800 ± nan"
    assert mean_std([0.7, 0.9]) == f"0.800 ± {np.std([0.7, 0.9], ddof=1):.3f}"
    md = to_markdown(pd.DataFrame({"Method": ["A"], "F1": ["0.800"]}))
    assert "| Method | F1 |" in md and "| A | 0.800 |" in md


def test_tuning_cache_persists_and_supports_covered_f1_and_extended_grid():
    sample = _synthetic_sample()
    data = Data.from_samples([sample])
    base = Params(fov_margin=0, median_size=3, tophat_radii=(2,), line_length=None,
                  kept_fraction=0.10, seed_fraction=None, min_area=0)
    best_f1 = search_pipeline(data, base, {"tophat_radii": [(2,)]}, metric="f1")
    cache_keys = set(data._singles)
    assert ("s1", 3, 2, None) in cache_keys

    # Second search must keep existing cached responses intact.
    best_cov = search_pipeline(data, base, {"tophat_radii": [(2,)]}, metric="covered_f1")
    assert cache_keys.issubset(data._singles)
    assert isinstance(best_f1, Params) and isinstance(best_cov, Params)
    assert "kept" in describe(best_f1)

    best_t = search_reference(data, lambda im, m: im, threshold_segmentation,
                              [20, 100, 200], metric="covered_f1")
    assert best_t == 100

    with pytest.raises(ValueError):
        search_pipeline(data, base, {}, metric="invalid")

    assert FRANGI_KEPT_FRACTIONS[0] == 0.03
    assert max(SEED_FRACTIONS_EXTENDED) >= 0.16
    ext_grid = response_grid(Params(), extended_grid=True)
    assert 7 in ext_grid["median_size"] and 27 in ext_grid["line_length"]
    pairs, _ = threshold_candidates(Params(), extended_grid=True)
    assert any(s == 0.16 for _, s in pairs)


def test_make_figures_has_cv_maps_guard(tmp_path):
    spec = importlib.util.spec_from_file_location("make_figures_mod",
                                                  ROOT / "scripts" / "make_figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    crops = [("02", slice(0, 4), slice(0, 4))]
    assert not mod.has_cv_maps(tmp_path, crops)
    (tmp_path / "segmentations").mkdir()
    (tmp_path / "probabilities").mkdir()
    np.savez(tmp_path / "segmentations" / "02.npz", pipeline=np.zeros((4, 4), dtype=bool))
    assert not mod.has_cv_maps(tmp_path, crops)
    np.savez(tmp_path / "probabilities" / "02_seed0.npz", probability=np.zeros((4, 4), dtype=np.float16))
    assert mod.has_cv_maps(tmp_path, crops)


def test_cv_compare_has_no_torch_dependency():
    tree = ast.parse((ROOT / "scripts" / "cv_compare.py").read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    assert "torch" not in imported
    assert "vessels.unet" not in imported


def test_cv_unet_merge_csv_preserves_zero_padded_ids(tmp_path):
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location("cv_unet_mod", ROOT / "scripts" / "cv_unet.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    path = tmp_path / "unet_thresholds.csv"
    row1 = pd.DataFrame([{"held_out": "01", "seed": 0, "val_image": "02",
                          "metric": "covered_f1", "threshold": 0.45}])
    row2 = pd.DataFrame([{"held_out": "01", "seed": 0, "val_image": "02",
                          "metric": "covered_f1", "threshold": 0.50}])
    row3 = pd.DataFrame([{"held_out": "01", "seed": 1, "val_image": "08",
                          "metric": "covered_f1", "threshold": 0.40}])
    for row in (row1, row2, row3):
        mod._merge_csv(path, row, ("held_out", "seed"), float_format="%.3f",
                       str_cols=("held_out", "val_image"))

    raw = path.read_text(encoding="utf-8")
    assert "01,0,02,covered_f1,0.500" in raw
    assert "01,1,08,covered_f1,0.400" in raw
    saved = pd.read_csv(path, dtype={"held_out": str, "val_image": str})
    assert len(saved) == 2
    assert list(saved["held_out"]) == ["01", "01"]
    assert list(saved["val_image"]) == ["02", "08"]
