"""Leave-one-out cross-validation of the U-Net.

For each of the 10 images, U-Nets are trained from scratch on the 9 other
images, one per seed, with the fixed recipe of vessels.unet, and applied to
the held-out image. Probabilities are binarised at vessels.unet.THRESHOLD
(0.5, fixed a priori).

Writes results/cross_validation/{unet_per_image.csv, unet_training.csv} and
the probability maps to results/cross_validation/probabilities/. Resumable: a
(fold, seed) whose probability map exists is not trained again. About two
hours on an Apple M1 Max.
"""

import argparse
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from vessels.data import DATASETS, load_dataset
from vessels.evaluation import evaluate, skeleton_coverage
from vessels.unet import STEPS, THRESHOLD, default_device, predict, select_threshold, train

OUT = Path(__file__).resolve().parents[1] / "results" / "cross_validation"
SEEDS = (0, 1, 2)
FOV_MARGIN = 3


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


def _save_csv_atomic(df, path, **kwargs):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            df.to_csv(handle, **kwargs)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _save_weights_atomic(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}_", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            torch.save(model.state_dict(), handle)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _merge_csv(path, new_df, key_cols, float_format="%.5f", str_cols=None):
    if path.exists():
        cols = set(str_cols or ()) | {key_cols[0]}
        existing = pd.read_csv(path, dtype={c: str for c in cols})
        merged = pd.concat([existing, new_df], ignore_index=True)
    else:
        merged = new_df.copy()
    merged = merged.drop_duplicates(subset=list(key_cols), keep="last")
    merged = merged.sort_values(list(key_cols)).reset_index(drop=True)
    _save_csv_atomic(merged, path, index=False, float_format=float_format)
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=OUT,
                        help="output directory (default: results/cross_validation)")
    parser.add_argument("--dataset", choices=DATASETS, default="iostar10",
                        help="dataset layout (default: iostar10)")
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="local directory for external datasets")
    parser.add_argument("--steps", type=int, default=STEPS, help=f"training steps (default: {STEPS})")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS),
                        help="random seeds per fold (default: 0 1 2)")
    parser.add_argument("--save-weights", action="store_true",
                        help="save state_dict checkpoints under <out>/weights/")
    parser.add_argument("--tta", action="store_true",
                        help="average predictions over the 8 dihedral (D4) symmetries")
    parser.add_argument("--rich-aug", action="store_true",
                        help="enable continuous rotation, scale, gamma and Gaussian noise")
    parser.add_argument("--cldice-weight", type=float, default=0.0,
                        help="weight of soft-clDice term added to BCE + Dice (default: 0.0)")
    parser.add_argument("--cldice-iters", type=int, default=5,
                        help="soft-skeletonisation iterations when cldice-weight > 0 (default: 5)")
    parser.add_argument("--val-split", action="store_true",
                        help="hold out 1 training image per (fold, seed) for early stopping & threshold")
    parser.add_argument("--val-every", type=int, default=200,
                        help="validation interval in steps when --val-split is set (default: 200)")
    parser.add_argument("--patience", type=int, default=None,
                        help="early-stopping patience in validation checks (default: none)")
    parser.add_argument("--val-metric", choices=("covered_f1", "f1", "dice"), default="covered_f1",
                        help="validation metric for checkpointing & threshold selection")
    args = parser.parse_args()

    out_dir = args.out
    prob_dir = out_dir / "probabilities"
    weights_dir = out_dir / "weights"
    log_path = out_dir / "unet_training.csv"
    thr_path = out_dir / "unet_thresholds.csv"
    prob_dir.mkdir(parents=True, exist_ok=True)

    samples = load_dataset(args.dataset, data_dir=args.data_dir, margin=FOV_MARGIN)
    by_id = {s.image_id: s for s in samples}
    ids = [s.image_id for s in samples]
    seeds = tuple(args.seeds)
    device = default_device()
    print(f"device {device}, torch {torch.__version__}, dataset {args.dataset} ({len(ids)} images), "
          f"{args.steps} steps, seeds {seeds}, tta={args.tta}, rich_aug={args.rich_aug}, "
          f"cldice={args.cldice_weight}, val_split={args.val_split}", flush=True)

    for held_out in ids:
        fold_train_ids = [i for i in ids if i != held_out]
        for seed in seeds:
            path = prob_dir / f"{held_out}_seed{seed}.npz"
            if path.exists():
                continue
            start = time.perf_counter()
            if args.val_split and len(fold_train_ids) >= 2:
                val_id = fold_train_ids[seed % len(fold_train_ids)]
                fit_ids = [i for i in fold_train_ids if i != val_id]
                val_s = by_id[val_id]
                val_data = ([val_s.image], [val_s.ground_truth], [val_s.fov])
            else:
                val_id, fit_ids, val_data = None, fold_train_ids, None

            model, log = train(
                [by_id[i].image for i in fit_ids],
                [by_id[i].ground_truth for i in fit_ids],
                [by_id[i].fov for i in fit_ids],
                seed=seed, steps=args.steps, device=device,
                rich_aug=args.rich_aug, cldice_weight=args.cldice_weight,
                cldice_iters=args.cldice_iters, val_data=val_data,
                val_every=args.val_every, patience=args.patience,
                val_metric=args.val_metric, tta_val=args.tta,
            )
            if args.save_weights:
                _save_weights_atomic(model, weights_dir / f"{held_out}_seed{seed}.pt")
            if val_id is not None:
                val_s = by_id[val_id]
                val_prob = predict(model, val_s.image, val_s.fov, device=device, tta=args.tta)
                chosen_thr = select_threshold([val_prob], [val_s.ground_truth], [val_s.fov],
                                              metric=args.val_metric)
                _merge_csv(thr_path, pd.DataFrame([{
                    "held_out": held_out, "seed": seed, "val_image": val_id,
                    "metric": args.val_metric, "threshold": chosen_thr,
                }]), ("held_out", "seed"), float_format="%.3f",
                    str_cols=("held_out", "val_image"))

            target = by_id[held_out]
            prob = predict(model, target.image, target.fov, device=device, tta=args.tta)
            _save_npz_atomic(path, probability=prob.astype(np.float16))
            log_df = pd.DataFrame(log)
            if not log_df.empty:
                log_df = log_df.assign(held_out=held_out, seed=seed)
                _merge_csv(log_path, log_df, ("held_out", "seed", "step"), float_format="%.5f")
                finite_losses = log_df["loss"].dropna()
                final_loss = finite_losses.iloc[-1] if not finite_losses.empty else float("nan")
            else:
                final_loss = float("nan")
            print(f"fold {held_out} seed {seed}: final loss {final_loss:.3f}, "
                  f"{time.perf_counter() - start:.0f} s", flush=True)

    thresholds = {}
    if args.val_split and thr_path.exists():
        thr_df = pd.read_csv(thr_path, dtype={"held_out": str, "val_image": str})
        thresholds = {(r.held_out, int(r.seed)): float(r.threshold) for r in thr_df.itertuples()}

    rows, rows_ann2 = [], []
    for held_out in ids:
        target = by_id[held_out]
        for seed in seeds:
            with np.load(prob_dir / f"{held_out}_seed{seed}.npz") as data:
                prob = data["probability"].astype(np.float32)
            thr = thresholds.get((held_out, seed), THRESHOLD)
            seg = target.fov & (prob >= thr)
            rows.append({"image": held_out, "seed": seed, **evaluate(seg, target.ground_truth),
                         "covered recall": skeleton_coverage(seg, target.ground_truth)})
            if target.ground_truth_2 is not None:
                gt2 = target.ground_truth_2
                rows_ann2.append({"image": held_out, "seed": seed, **evaluate(seg, gt2),
                                  "covered recall": skeleton_coverage(seg, gt2)})
    table = pd.DataFrame(rows)
    _save_csv_atomic(table, out_dir / "unet_per_image.csv", index=False, float_format="%.4f")
    if rows_ann2:
        _save_csv_atomic(pd.DataFrame(rows_ann2), out_dir / "unet_per_image_ann2.csv",
                         index=False, float_format="%.4f")
    print(table.groupby("image")[["precision", "recall", "f1", "dice"]].mean().round(3))


if __name__ == "__main__":
    main()
