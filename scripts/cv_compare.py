"""Compare the pipeline, the references and the U-Net over the cross-validation.

Reads the outputs of scripts/cv_pipeline.py and scripts/cv_unet.py. Every
image is scored by methods tuned or trained without it. U-Net scores are
averaged over seeds for each image.

- scores of every method, with the skeleton coverage (a recall that does not
  depend on the predicted skeleton length) and its F1;
- paired comparison of the pipeline and the U-Net image by image;
- recall by annotated vessel width;
- annotation style: among the structures the pipeline detects, does the U-Net
  detect the unannotated ones as often as the annotated thin vessels of the
  same local contrast? A network learns what the annotator marks, so it may
  learn to ignore faint vessels the annotator left out.

Writes results/cross_validation/{summary.md, comparison_per_image.csv,
recall_by_width.csv, style_by_contrast.csv, unet_seeds.csv}.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.stats import binomtest, wilcoxon
from skimage.morphology import skeletonize

from vessels.data import ALL_IDS, fov_mask, load_ground_truth, load_image
from vessels.evaluation import (THIN_WIDTH, WIDTH_EDGES, WIDTH_LABELS, evaluate, f1_score,
                                skeleton_coverage, vessel_width_map)
from vessels.morphology import area_opening, black_tophat
from vessels.pipeline import Params
from vessels.reporting import mean_std, to_markdown
from vessels.thresholding import UNET_THRESHOLD as THRESHOLD

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "cross_validation"
METHODS = ["threshold", "frangi", "pipeline", "unet"]
LABELS = {"threshold": "Global threshold", "frangi": "Frangi vesselness",
          "pipeline": "Morphological pipeline", "unet": "U-Net"}
METRICS = ["precision", "recall", "f1", "dice", "covered recall", "covered f1"]
SEEDS = (0, 1, 2)
PARAMS_PATH = ROOT / "results" / "pipeline" / "params.json"
DEFAULT_PARAMS = Params.from_json(PARAMS_PATH) if PARAMS_PATH.exists() else Params()
FOV_MARGIN = DEFAULT_PARAMS.fov_margin
MIN_AREA = DEFAULT_PARAMS.min_area
NEAR = 2
CONTRAST_EDGES = [0, 5, 10, 15, 20, 30, np.inf]


def with_covered_f1(df):
    p, c = df["precision"], df["covered recall"]
    return df.assign(**{"covered f1": np.where(p + c > 0, 2 * p * c / (p + c), 0.0)})


def load_scores(out_dir=OUT):
    pipe = pd.read_csv(out_dir / "pipeline_per_image.csv", dtype={"image": str})
    seeds = with_covered_f1(pd.read_csv(out_dir / "unet_per_image.csv", dtype={"image": str}))
    unet = seeds.groupby("image", as_index=False)[METRICS].mean().assign(method="unet")
    return pd.concat([with_covered_f1(pipe), unet], ignore_index=True), seeds


def unet_probabilities(image_id, out_dir=OUT, seeds=SEEDS):
    probs = []
    for s in seeds:
        with np.load(out_dir / "probabilities" / f"{image_id}_seed{s}.npz") as data:
            probs.append(data["probability"].astype(np.float32))
    return probs


def unet_segmentations(image_id, mask, out_dir=OUT, seeds=SEEDS, threshold=THRESHOLD):
    return [mask & (p >= threshold) for p in unet_probabilities(image_id, out_dir, seeds)]


def _standardized_style(style):
    """Raw (unstratified) and contrast-standardized U-Net detection rates."""
    piv_n = style.pivot(index="contrast bin", columns="kind", values="pixels").fillna(0)
    piv_f = style.pivot(index="contrast bin", columns="kind", values="found by unet").fillna(0)
    ann, unann = "annotated thin vessel", "not annotated"
    shared = (piv_n[ann] > 0) & (piv_n[unann] > 0)
    rate_ann = piv_f.loc[shared, ann] / piv_n.loc[shared, ann]
    rate_unann = piv_f.loc[shared, unann] / piv_n.loc[shared, unann]

    schemes = {
        "pooled": piv_n.loc[shared, ann] + piv_n.loc[shared, unann],
        "annotated": piv_n.loc[shared, ann],
        "unannotated": piv_n.loc[shared, unann],
    }
    rows = [{
        "weighting": "raw",
        "annotated rate": piv_f[ann].sum() / piv_n[ann].sum(),
        "unannotated rate": piv_f[unann].sum() / piv_n[unann].sum(),
        "annotated pixels": int(piv_n[ann].sum()),
        "unannotated pixels": int(piv_n[unann].sum()),
    }]
    for name, weights in schemes.items():
        w = weights / weights.sum()
        rows.append({
            "weighting": name,
            "annotated rate": float((w * rate_ann).sum()),
            "unannotated rate": float((w * rate_unann).sum()),
            "annotated pixels": int(piv_n.loc[shared, ann].sum()),
            "unannotated pixels": int(piv_n.loc[shared, unann].sum()),
        })
    return pd.DataFrame(rows)


def _safe_wilcoxon(diff):
    if np.allclose(diff, 0):
        return 1.0
    return float(wilcoxon(diff).pvalue)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=OUT,
                        help="cross-validation results directory (default: results/cross_validation)")
    args = parser.parse_args()
    out_dir = args.out

    scores, seeds = load_scores(out_dir)
    scores.to_csv(out_dir / "comparison_per_image.csv", index=False, float_format="%.4f")

    # Seed variability of the U-Net.
    spread = seeds.groupby("image").f1.agg(["min", "max", "std"]).reset_index()
    spread.to_csv(out_dir / "unet_seeds.csv", index=False, float_format="%.4f")

    # Paired comparison, image by image.
    wide = scores.pivot(index="image", columns="method", values="f1")
    diff = wide["pipeline"] - wide["unet"]
    wide_cov = scores.pivot(index="image", columns="method", values="covered f1")
    diff_cov = wide_cov["pipeline"] - wide_cov["unet"]
    paired = {
        "images": len(diff), "pipeline better": int((diff > 0).sum()),
        "mean difference": diff.mean(), "min difference": diff.min(), "max difference": diff.max(),
        "wilcoxon p": _safe_wilcoxon(diff),
        "sign test p": binomtest(int((diff > 0).sum()), len(diff)).pvalue,
        "covered: pipeline better": int((diff_cov > 0).sum()),
        "covered: mean difference": diff_cov.mean(),
        "covered: wilcoxon p": _safe_wilcoxon(diff_cov),
    }
    pd.DataFrame([paired]).to_csv(out_dir / "paired.csv", index=False, float_format="%.4f")

    # Optional per-fold/seed validation thresholds (from v2 --val-split runs).
    seed_ids = tuple(sorted(int(s) for s in seeds["seed"].unique()))
    thr_path = out_dir / "unet_thresholds.csv"
    thr_map = {}
    if thr_path.exists():
        thr_df = pd.read_csv(thr_path, dtype={"held_out": str})
        thr_map = {(r.held_out, int(r.seed)): float(r.threshold) for r in thr_df.itertuples()}

    # Recall by unbiased width, annotation style, 3-seed U-Net ensemble & Frangi + area opening.
    width_counts = {m: np.zeros((2, len(WIDTH_LABELS))) for m in METHODS}
    style_rows, fp_rows, ens_rows, frangi_area_rows = [], [], [], []
    image_ids = [i for i in ALL_IDS if i in set(scores["image"])]
    for i in image_ids:
        image, gt = load_image(i), load_ground_truth(i)
        mask = fov_mask(image.shape, FOV_MARGIN)
        gt_skel = skeletonize(gt)
        width_map = vessel_width_map(gt)
        width_class = np.digitize(width_map[gt_skel], WIDTH_EDGES) - 1
        with np.load(out_dir / "segmentations" / f"{i}.npz") as stored:
            segs = {m: [stored[m]] for m in ("threshold", "frangi", "pipeline")}
        probs = unet_probabilities(i, out_dir, seed_ids)
        segs["unet"] = [mask & (p >= thr_map.get((i, s), THRESHOLD))
                        for s, p in zip(seed_ids, probs)]

        # 3-seed probability ensemble (mean probability map thresholded once).
        ens_thr = float(np.mean([thr_map.get((i, s), THRESHOLD) for s in seed_ids]))
        ens_seg = mask & (np.mean(probs, axis=0) >= ens_thr)
        ens_sc = evaluate(ens_seg, gt, gt_skel)
        ens_cov = skeleton_coverage(ens_seg, gt, gt_skel)
        ens_rows.append({"image": i, **ens_sc, "covered recall": ens_cov,
                         "covered f1": f1_score(ens_sc["precision"], ens_cov)})

        # Fair Frangi post-processing: apply the same area opening as the pipeline.
        fa_seg = area_opening(segs["frangi"][0], MIN_AREA) if MIN_AREA else segs["frangi"][0]
        fa_sc = evaluate(fa_seg, gt, gt_skel)
        fa_cov = skeleton_coverage(fa_seg, gt, gt_skel)
        frangi_area_rows.append({"image": i, **fa_sc, "covered recall": fa_cov,
                                 "covered f1": f1_score(fa_sc["precision"], fa_cov)})

        dist_to_gt = ndi.distance_transform_edt(~gt)
        for m, seg_list in segs.items():
            for seg in seg_list:
                covered = seg[gt_skel]
                for k in range(len(WIDTH_LABELS)):
                    width_counts[m][0, k] += (width_class == k).sum() / len(seg_list)
                    width_counts[m][1, k] += covered[width_class == k].sum() / len(seg_list)
                seg_skel = skeletonize(seg)
                false_pos = seg_skel & ~gt
                fp_rows.append({"image": i, "method": m, "false positives": false_pos.sum(),
                                "far": (false_pos & (dist_to_gt > NEAR)).sum(),
                                "weight": 1 / len(seg_list)})

        # Structures the pipeline detects: annotated thin vessels, and unannotated ones
        # (pipeline centreline more than NEAR px from any annotated vessel).
        pipeline = segs["pipeline"][0]
        contrast = black_tophat(image, 4)
        annotated = gt_skel & (width_map < THIN_WIDTH) & pipeline
        unannotated = skeletonize(pipeline) & (dist_to_gt > NEAR)
        for kind, pixels in (("annotated thin vessel", annotated), ("not annotated", unannotated)):
            bins = np.digitize(contrast[pixels], CONTRAST_EDGES) - 1
            found = np.mean([seg[pixels] for seg in segs["unet"]], axis=0)
            for b in range(len(CONTRAST_EDGES) - 1):
                sel = bins == b
                style_rows.append({"image": i, "kind": kind, "contrast bin": b,
                                   "pixels": sel.sum(), "found by unet": found[sel].sum()})

    ens_df = pd.DataFrame(ens_rows)
    ens_df.to_csv(out_dir / "unet_ensemble_per_image.csv", index=False, float_format="%.4f")
    fa_df = pd.DataFrame(frangi_area_rows)
    fa_df.to_csv(out_dir / "frangi_area_per_image.csv", index=False, float_format="%.4f")

    widths = pd.DataFrame([{"method": m, "width": label,
                            "centreline": width_counts[m][0, k], "covered": width_counts[m][1, k],
                            "recall": width_counts[m][1, k] / width_counts[m][0, k]}
                           for m in METHODS for k, label in enumerate(WIDTH_LABELS)])
    widths.to_csv(out_dir / "recall_by_width.csv", index=False, float_format="%.4f")

    style = pd.DataFrame(style_rows).groupby(["kind", "contrast bin"], as_index=False)[
        ["pixels", "found by unet"]].sum()
    style["rate"] = style["found by unet"] / style["pixels"].where(style["pixels"] > 0)
    style["contrast"] = [f"[{CONTRAST_EDGES[b]:g}, {CONTRAST_EDGES[b + 1]:g})"
                         for b in style["contrast bin"]]
    style.to_csv(out_dir / "style_by_contrast.csv", index=False, float_format="%.4f")
    style_summary = _standardized_style(style)
    style_summary.to_csv(out_dir / "style_summary.csv", index=False, float_format="%.4f")
    std_by_w = style_summary.set_index("weighting")

    fp = pd.DataFrame(fp_rows)
    fp = fp.assign(fp=fp["false positives"] * fp.weight, far_w=fp.far * fp.weight) \
        .groupby("method")[["fp", "far_w"]].sum()
    fp["far share"] = fp.far_w / fp.fp

    # Summary.
    table = scores.groupby("method")[METRICS].agg(list).loc[METHODS]
    rows = [[LABELS[m]] + [mean_std(table.loc[m, c]) for c in METRICS] for m in METHODS]
    rows.append([f"Frangi + area opening ({MIN_AREA} px)"] + [mean_std(fa_df[c]) for c in METRICS])
    rows.append([f"U-Net ({len(seed_ids)}-seed ensemble)"] + [mean_std(ens_df[c]) for c in METRICS])
    summary = pd.DataFrame(rows, columns=["Method", "Precision", "Recall", "F1", "Dice",
                                          "Covered recall", "Covered F1"])
    per_image = wide[METHODS].assign(**{"U-Net seed range": [
        f"{a:.3f}–{b:.3f}" for a, b in spread.set_index("image").loc[wide.index, ["min", "max"]].to_numpy()]})
    per_image = per_image.rename(columns=LABELS).map(lambda v: f"{v:.3f}" if isinstance(v, float) else v)
    width_md = widths.pivot(index="width", columns="method", values="recall").loc[list(WIDTH_LABELS), METHODS]
    style_md = style.pivot(index="contrast", columns="kind", values="rate")
    style_md = style_md.loc[[f"[{CONTRAST_EDGES[b]:g}, {CONTRAST_EDGES[b + 1]:g})"
                             for b in range(len(CONTRAST_EDGES) - 1)]]
    counts = style.pivot(index="contrast", columns="kind", values="pixels").loc[style_md.index]
    style_md = pd.DataFrame({f"{k} (rate, pixels)": [f"{r:.2f} ({int(n)})" if n else "–"
                                                     for r, n in zip(style_md[k], counts[k])]
                             for k in style_md.columns}, index=style_md.index)
    (out_dir / "summary.md").write_text(
        "# Leave-one-out cross-validation\n\n"
        "Each image is scored by methods tuned (pipeline, references) or trained\n"
        f"(U-Net, {len(seed_ids)} seeds averaged) on the {len(image_ids) - 1} other images. "
        "Mean ± standard deviation\n"
        f"over the {len(image_ids)} images. Covered recall: share of the annotated skeleton inside\n"
        "the segmentation, which does not depend on the predicted skeleton length.\n\n"
        f"{to_markdown(summary)}\n\n"
        "## Pipeline against U-Net, image by image (F1)\n\n"
        f"{to_markdown(per_image.reset_index())}\n\n"
        f"- Pipeline better on {paired['pipeline better']} of {paired['images']} images; mean "
        f"difference {paired['mean difference']:+.3f} (from {paired['min difference']:+.3f} to "
        f"{paired['max difference']:+.3f}); Wilcoxon signed-rank p = {paired['wilcoxon p']:.3f}, "
        f"sign test p = {paired['sign test p']:.3f}.\n"
        f"- With the covered recall: pipeline better on {paired['covered: pipeline better']} images, "
        f"mean difference {paired['covered: mean difference']:+.3f}, Wilcoxon p = "
        f"{paired['covered: wilcoxon p']:.3f}.\n"
        f"- U-Net seed spread: mean standard deviation of F1 across seeds "
        f"{spread['std'].mean():.3f} per image; averaging the {len(seed_ids)} seed probability maps "
        f"before thresholding reaches F1 = {ens_df['f1'].mean():.4f} "
        f"(Dice = {ens_df['dice'].mean():.4f}, covered F1 = {ens_df['covered f1'].mean():.4f}).\n"
        f"- Adding area opening ({MIN_AREA} px) to saved LOO Frangi masks without re-tuning "
        f"the kept fraction shifts F1 from {wide['frangi'].mean():.4f} to {fa_df['f1'].mean():.4f} "
        f"(precision {table.loc['frangi', 'precision'] and np.mean(table.loc['frangi', 'precision']):.3f} "
        f"→ {fa_df['precision'].mean():.3f}, recall {np.mean(table.loc['frangi', 'recall']):.3f} "
        f"→ {fa_df['recall'].mean():.3f}; re-tuned test results are in results/analysis/frangi_fair.csv).\n\n"
        "## Recall by annotated vessel width (unbiased 2×-upsampled EDT)\n\n"
        f"{to_markdown(width_md.rename(columns=LABELS).map(lambda v: f'{v:.2f}').reset_index())}\n\n"
        "## Annotation style\n\n"
        "Share of the structures detected by the pipeline that the U-Net also segments,\n"
        "by local contrast (black top-hat of the raw image, radius 4, gray levels).\n"
        "Annotated thin vessels are 1 to 2 px wide; \"not annotated\" are pipeline\n"
        f"centreline pixels more than {NEAR} px from any annotated vessel.\n\n"
        f"{to_markdown(style_md.reset_index())}\n\n"
        f"- Overall (unstratified): {std_by_w.loc['raw', 'annotated rate']:.1%} of annotated thin "
        f"vessels vs {std_by_w.loc['raw', 'unannotated rate']:.1%} of unannotated structures.\n"
        f"- Contrast-standardized (pooled bin weights): "
        f"{std_by_w.loc['pooled', 'annotated rate']:.1%} vs "
        f"{std_by_w.loc['pooled', 'unannotated rate']:.1%} "
        f"(annotated weights: {std_by_w.loc['annotated', 'annotated rate']:.1%} vs "
        f"{std_by_w.loc['annotated', 'unannotated rate']:.1%}; "
        f"unannotated weights: {std_by_w.loc['unannotated', 'annotated rate']:.1%} vs "
        f"{std_by_w.loc['unannotated', 'unannotated rate']:.1%}).\n\n"
        "False positives more than 2 px from any annotated vessel: " +
        ", ".join(f"{LABELS[m]} {fp.loc[m, 'far share']:.0%}" for m in METHODS) + ".\n",
        encoding="utf-8",
    )
    print((out_dir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
