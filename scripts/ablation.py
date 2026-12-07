"""Ablation study of the morphological pipeline.

Cumulative rows add one step at a time, starting from a bare black top-hat.
Remove-one rows drop one step from the full pipeline. Parameters are chosen
on the tune images (best mean F1 over a grid) with one rule:

- a cumulative row that changes the vessel response re-tunes all response
  parameters introduced so far, since they interact (e.g. the best median
  size changes once line openings are added);
- every row re-tunes the threshold parameters;
- remove-one rows keep the other parameters of the full pipeline (only the
  radius is re-tuned for the single-scale row).

All rows, references included, share the same field of view (course disk
eroded by 3 px). The search itself is in vessels.tuning. Takes a few minutes.

Writes results/pipeline/{ablation.md, ablation.csv, per_image.csv, params.json}.
``--test`` also evaluates every row on the test images with the parameters
chosen on tune; it is meant to be run once, for the final numbers.
"""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from vessels.baselines import frangi_response, threshold_segmentation
from vessels.data import TEST_IDS, TUNE_IDS, group
from vessels.pipeline import binarize
from vessels.reporting import mean_std, to_markdown
from vessels.thresholding import rank_threshold
from vessels.tuning import (BARE, FRANGI_KEPT_FRACTIONS, SINGLE_RADII, SUPPORTED_METRICS,
                            THRESHOLDS_T, Data, describe, response_grid, search_pipeline,
                            search_reference)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "pipeline"
METRICS = ["precision", "recall", "f1", "dice"]
RESPONSE = "all response parameters"

# (label, change applied to the previous parameters, structural grid to search)
CUMULATIVE = [
    ("Black top-hat", {}, RESPONSE),
    ("+ median filter", {"median_size": 3}, RESPONSE),
    ("+ line openings", {"line_length": 15}, RESPONSE),
    ("+ multi-scale", {"tophat_radii": (2, 3, 4)}, RESPONSE),
    ("+ hysteresis", {"seed_fraction": 0.08}, {}),
    ("+ area opening", {"min_area": 50}, {}),
]
REMOVE_ONE = [
    ("without median filter", {"median_size": None}, {}),
    ("without line openings", {"line_length": None}, {}),
    ("single scale", {"tophat_radii": (3,)}, {"tophat_radii": SINGLE_RADII}),
    ("without hysteresis", {"seed_fraction": None}, {}),
    ("without area opening", {"min_area": 0}, {}),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--test", action="store_true", help="also evaluate on the test images")
    parser.add_argument("--metric", choices=SUPPORTED_METRICS, default="f1",
                        help="objective used to select parameters on the tune set (default: f1)")
    parser.add_argument("--extended-grid", action="store_true",
                        help="use wider v2 search bounds (median 3..7, L 11..27, seeds 0.03..0.16)")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR,
                        help="output directory (default: results/pipeline)")
    args = parser.parse_args()

    out_dir = args.out
    metric = args.metric
    extended = args.extended_grid
    include_covered = metric == "covered_f1"
    tune = Data(TUNE_IDS)
    test = Data(TEST_IDS) if args.test else None
    rows, per_image = [], []

    def add(kind, label, config, segment):
        """segment(data, image_id) -> boolean segmentation."""
        row = {"kind": kind, "step": label, "parameters": config}
        for split, data in (("tune", tune), ("test", test)):
            if data is None:
                continue
            scores = data.scores({i: segment(data, i) for i in data.ids},
                                 include_covered=include_covered)
            row.update({f"{split} {m}": mean_std(scores[m]) for m in METRICS})
            row[f"{split} f1 mean"] = scores.f1.mean()
            if include_covered:
                row[f"{split} covered_f1"] = mean_std(scores["covered_f1"])
                row[f"{split} covered_f1 mean"] = scores["covered_f1"].mean()
            per_image.append(scores.assign(kind=kind, step=label, split=split,
                                           group=[group(i) for i in scores.index])
                             .rename_axis("image").reset_index())
        rows.append(row)
        print(f"{label:24s} tune {metric} = {row[f'tune {metric} mean']:.3f}   ({config})",
              flush=True)

    t = search_reference(tune, lambda image, mask: image, threshold_segmentation,
                         THRESHOLDS_T, metric=metric)
    add("reference", "Global threshold", f"T = {t}",
        lambda d, i: threshold_segmentation(d.images[i], d.mask_for(i), t))
    f = search_reference(tune, frangi_response, rank_threshold,
                         FRANGI_KEPT_FRACTIONS, metric=metric)
    add("reference", "Frangi vesselness", f"kept {f:.2f}",
        lambda d, i: rank_threshold(frangi_response(d.images[i], d.mask_for(i)),
                                    d.mask_for(i), f))

    def add_pipeline(kind, label, params):
        add(kind, label, describe(params),
            lambda d, i: binarize(d.response(i, params), d.mask_for(i), params))

    params = BARE
    for label, change, grid in CUMULATIVE:
        params = replace(params, **change)
        step_grid = response_grid(params, extended_grid=extended) if grid == RESPONSE else grid
        params = search_pipeline(tune, params, step_grid, metric=metric, extended_grid=extended)
        add_pipeline("cumulative", label, params)
    final = params
    for label, change, grid in REMOVE_ONE:
        add_pipeline("remove-one", label,
                     search_pipeline(tune, replace(final, **change), grid,
                                     metric=metric, extended_grid=extended))

    out_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    score_col = f"tune {metric} mean"
    delta_col = "Δ tune F1" if metric == "f1" else f"Δ tune {metric}"
    vals = table[score_col]
    full_val = vals[table.step == CUMULATIVE[-1][0]].item()
    table[delta_col] = np.where(table.kind == "cumulative", vals - vals.shift(),
                                np.where(table.kind == "remove-one", vals - full_val, np.nan))
    table.loc[table.step == CUMULATIVE[0][0], delta_col] = np.nan
    table.to_csv(out_dir / "ablation.csv", index=False, float_format="%.4f")
    pd.concat(per_image).to_csv(out_dir / "per_image.csv", index=False, float_format="%.4f")
    (out_dir / "params.json").write_text(json.dumps(asdict(final), indent=2) + "\n",
                                         encoding="utf-8")

    delta = table[delta_col].map(lambda v: "" if np.isnan(v) else f"{v:+.3f}")
    sections = []
    for split in ("tune", "test") if args.test else ("tune",):
        cols = ["step", "parameters"] + [f"{split} {m}" for m in METRICS]
        col_names = ["Step", "Parameters (chosen on tune)", "Precision", "Recall", "F1", "Dice"]
        if include_covered:
            cols.append(f"{split} covered_f1")
            col_names.append("clDice")
        for kind, title in (("reference", "Reference methods"),
                            ("cumulative", "Cumulative: one step added per row"),
                            ("remove-one", "Remove-one: full pipeline minus one step")):
            part = table.loc[table.kind == kind, cols].copy()
            part.columns = col_names
            if split == "tune" and kind != "reference":
                part["Δ F1" if metric == "f1" else "Δ clDice"] = delta[table.kind == kind]
            if split == "test":
                part["F1 on tune"] = table.loc[table.kind == kind, "tune f1"]
            sections.append(f"### {title} ({split} set)\n\n{to_markdown(part)}")
    (out_dir / "ablation.md").write_text(
        "# Ablation study\n\n"
        f"Selection metric on tune: `{metric}`"
        f"{' (extended grid)' if extended else ''}.\n"
        "Mean ± standard deviation over images. Precision and recall are the\n"
        "skeleton-based scores of the course; Dice is pixel-wise. Δ is the\n"
        "change from the previous row (cumulative) or from the full pipeline\n"
        "(remove-one).\n\n" + "\n\n".join(sections) + "\n",
        encoding="utf-8",
    )
    print(f"\nFinal parameters: {describe(final)}")


if __name__ == "__main__":
    main()
