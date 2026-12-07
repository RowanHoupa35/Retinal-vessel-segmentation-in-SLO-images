"""Leave-one-out cross-validation of the pipeline and the reference methods.

For each of the 10 images, the pipeline (vessels.tuning.tune_full_pipeline,
the rule of the ablation study), the global threshold and Frangi are tuned on
the 9 other images and evaluated on the held-out one. Folds run in parallel
on the CPU; about ten minutes.

Writes results/cross_validation/{pipeline_folds.csv, pipeline_per_image.csv}
and the held-out segmentations to results/cross_validation/segmentations/.
"""

import argparse
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from vessels.baselines import frangi_response, threshold_segmentation
from vessels.data import DATASETS, load_dataset
from vessels.evaluation import evaluate, skeleton_coverage
from vessels.pipeline import binarize
from vessels.thresholding import rank_threshold
from vessels.tuning import (FOV_MARGIN, SUPPORTED_METRICS, Data, describe,
                            precompute_single_scales, tune_full_pipeline, tune_references)

OUT = Path(__file__).resolve().parents[1] / "results" / "cross_validation"
WORKERS = 5
_STATE = {}


def _save_npz_atomic(path, **arrays):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}_", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _init_worker(samples, cache, seg_dir, metric, extended_grid):
    _STATE.update(samples=samples, cache=cache, seg_dir=seg_dir,
                  metric=metric, extended_grid=extended_grid)


def run_fold(held_out):
    samples = _STATE["samples"]
    cache = _STATE["cache"]
    metric = _STATE["metric"]
    extended = _STATE["extended_grid"]
    train = Data.from_samples([s for s in samples if s.image_id != held_out], cache=cache)
    params = tune_full_pipeline(train, metric=metric, extended_grid=extended)
    threshold, kept = tune_references(train, metric=metric)

    sample = next(s for s in samples if s.image_id == held_out)
    test = Data.from_samples([sample], cache=cache)
    image, gt, mask = sample.image, sample.ground_truth, sample.fov
    segs = {
        "pipeline": binarize(test.response(held_out, params), mask, params),
        "frangi": rank_threshold(frangi_response(image, mask), mask, kept),
        "threshold": threshold_segmentation(image, mask, threshold),
    }
    _save_npz_atomic(_STATE["seg_dir"] / f"{held_out}.npz", **segs)
    rows = [{"image": held_out, "method": name, **evaluate(seg, gt),
             "covered recall": skeleton_coverage(seg, gt)} for name, seg in segs.items()]
    rows_ann2 = []
    if sample.ground_truth_2 is not None:
        gt2 = sample.ground_truth_2
        rows_ann2 = [{"image": held_out, "method": name, **evaluate(seg, gt2),
                      "covered recall": skeleton_coverage(seg, gt2)} for name, seg in segs.items()]
    fold = {"held_out": held_out, **{k: (list(v) if isinstance(v, tuple) else v)
                                     for k, v in asdict(params).items()},
            "description": describe(params), "threshold T": threshold, "frangi kept": kept,
            "metric": metric, "extended_grid": extended}
    return fold, rows, rows_ann2


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--metric", choices=SUPPORTED_METRICS, default="f1",
                        help="selection objective inside each training fold (default: f1)")
    parser.add_argument("--extended-grid", action="store_true",
                        help="use wider v2 parameter bounds")
    parser.add_argument("--workers", type=int, default=WORKERS,
                        help=f"CPU worker processes (default: {WORKERS})")
    parser.add_argument("--out", type=Path, default=OUT,
                        help="output directory (default: results/cross_validation)")
    parser.add_argument("--dataset", choices=DATASETS, default="iostar10",
                        help="dataset layout (default: iostar10)")
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="local directory for external datasets")
    args = parser.parse_args()

    out_dir = args.out
    seg_dir = out_dir / "segmentations"
    seg_dir.mkdir(parents=True, exist_ok=True)
    samples = load_dataset(args.dataset, data_dir=args.data_dir, margin=FOV_MARGIN)
    ids = [s.image_id for s in samples]
    print(f"Precomputing single-scale responses for {len(samples)} images "
          f"(dataset={args.dataset}, metric={args.metric}, extended={args.extended_grid})...",
          flush=True)
    cache = precompute_single_scales({s.image_id: s.image for s in samples},
                                     extended_grid=args.extended_grid)
    print(f"Cached {len(cache)} single-scale responses.", flush=True)

    folds, rows, rows_ann2 = [], [], []
    if args.workers <= 1:
        _init_worker(samples, cache, seg_dir, args.metric, args.extended_grid)
        results = map(run_fold, ids)
        for fold, fold_rows, fold_ann2 in results:
            folds.append(fold)
            rows += fold_rows
            rows_ann2 += fold_ann2
            print(f"fold {fold['held_out']}: {fold['description']}, T = {fold['threshold T']}, "
                  f"Frangi kept {fold['frangi kept']:.2f}", flush=True)
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(samples, cache, seg_dir, args.metric, args.extended_grid),
        ) as pool:
            for fold, fold_rows, fold_ann2 in pool.map(run_fold, ids):
                folds.append(fold)
                rows += fold_rows
                rows_ann2 += fold_ann2
                print(f"fold {fold['held_out']}: {fold['description']}, T = {fold['threshold T']}, "
                      f"Frangi kept {fold['frangi kept']:.2f}", flush=True)

    pd.DataFrame(folds).to_csv(out_dir / "pipeline_folds.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "pipeline_per_image.csv", index=False, float_format="%.4f")
    if rows_ann2:
        pd.DataFrame(rows_ann2).to_csv(out_dir / "pipeline_per_image_ann2.csv",
                                       index=False, float_format="%.4f")
    print(table.groupby("method")[["precision", "recall", "f1", "dice"]].agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    main()
