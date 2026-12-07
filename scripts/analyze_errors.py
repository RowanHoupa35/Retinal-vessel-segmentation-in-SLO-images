"""Error analysis on the test images. No parameter is chosen here.

- recall by annotated vessel width;
- position of the false positives relative to the annotated vessels;
- local contrast of detected, missed and unannotated structures;
- precision-recall curves through the operating points chosen on tune;
- the course recall against the share of the annotated skeleton covered;
- sensitivity of the metric to deformations of the annotation (all 10
  annotations, no method involved);
- run time of the pipeline.

Also describes the annotations of the 10 images (no method involved).

Writes results/analysis/{recall_by_width.csv, contrast.csv, pr_curves.csv,
false_positives.csv, recall_definitions.csv, metric_sensitivity.csv,
runtime.csv, dataset.csv, frangi_wide.csv, errors.md}.

frangi_wide.csv explains a weakness of the Frangi reference on the tune images:
its coverage of wide vessels with the scales used and with scales up to 6 px.
"""

import platform
import re
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.ndimage import median_filter
from skimage.filters import frangi
from skimage.morphology import dilation, disk, erosion, reconstruction, skeletonize

from vessels.baselines import FRANGI_SIGMAS, frangi_response, threshold_segmentation
from vessels.data import (ALL_IDS, TEST_IDS, TUNE_IDS, fov_mask, group, load_ground_truth,
                          load_image)
from vessels.evaluation import (THIN_WIDTH, WIDTH_EDGES, WIDTH_LABELS, evaluate, f1_score,
                                skeleton_coverage, vessel_width_map, vessel_widths)
from vessels.morphology import EIGHT_CONNECTED, area_opening, black_tophat, sup_of_line_openings
from vessels.pipeline import Params, binarize, segment, vessel_response
from vessels.reporting import to_markdown
from vessels.thresholding import hysteresis, rank_threshold, reconstruct_by_labelling
from vessels.tuning import FRANGI_KEPT_FRACTIONS

ROOT = Path(__file__).resolve().parents[1]
PIPELINE_DIR = ROOT / "results" / "pipeline"
RESULTS_DIR = ROOT / "results" / "analysis"


def _load_pipeline_params():
    path = PIPELINE_DIR / "params.json"
    return Params.from_json(path) if path.exists() else Params()


def _load_reference_params():
    threshold_t, frangi_kept = 80, 0.07
    path = PIPELINE_DIR / "ablation.csv"
    if path.exists():
        ablation = pd.read_csv(path)
        t_rows = ablation.loc[ablation.step == "Global threshold", "parameters"]
        if not t_rows.empty:
            match = re.search(r"T\s*=\s*(\d+)", str(t_rows.iloc[0]))
            if match:
                threshold_t = int(match.group(1))
        f_rows = ablation.loc[ablation.step == "Frangi vesselness", "parameters"]
        if not f_rows.empty:
            match = re.search(r"kept\s+([\d.]+)", str(f_rows.iloc[0]))
            if match:
                frangi_kept = float(match.group(1))
    return threshold_t, frangi_kept


PARAMS = _load_pipeline_params()
THRESHOLD_T, FRANGI_KEPT = _load_reference_params()
PIPELINE, FRANGI, THRESHOLD = "Morphological pipeline", "Frangi vesselness", "Global threshold"

NEAR = 2  # px: a false positive this close to an annotated vessel is an alignment error


def sweep(responses, gts, segment, values):
    rows = []
    for v in values:
        scores = [evaluate(segment(responses[i], v), gts[i]) for i in TEST_IDS]
        rows.append({"param": v, **{m: np.mean([s[m] for s in scores])
                                    for m in ("precision", "recall", "f1")}})
    return rows


def recall_definitions(segs, gts):
    """Course recall TP / (TP + FN), with TP counted on the predicted skeleton and
    FN on the annotated one, against the share of the annotated skeleton covered
    (the "topology sensitivity" of clDice, Shit et al. 2021)."""
    rows = []
    for method in (PIPELINE, FRANGI, THRESHOLD):
        for i in TEST_IDS:
            seg, gt = segs[i][method], gts[i]
            seg_skel, gt_skel = skeletonize(seg), skeletonize(gt)
            scores = evaluate(seg, gt, gt_skel)
            covered = skeleton_coverage(seg, gt, gt_skel)
            denom = (gt_skel & seg).sum()
            rows.append({"method": method, "image": i, "precision": scores["precision"],
                         "course recall": scores["recall"], "covered recall": covered,
                         "course f1": scores["f1"],
                         "covered f1": f1_score(scores["precision"], covered),
                         "length ratio": (seg_skel & gt).sum() / denom if denom else 0.0})
    return pd.DataFrame(rows)


def metric_sensitivity():
    """Scores of deformed annotations evaluated against the annotation itself."""
    shift = lambda g, k: np.pad(g, ((0, 0), (k, 0)))[:, :g.shape[1]]
    deformations = {
        "annotation itself": lambda g: g,
        "dilated by 1 px": lambda g: dilation(g, disk(1)),
        "dilated by 2 px": lambda g: dilation(g, disk(2)),
        "dilated by 4 px": lambda g: dilation(g, disk(4)),
        "eroded by 1 px": lambda g: erosion(g, disk(1)),
        "shifted by 1 px": lambda g: shift(g, 1),
        "shifted by 2 px": lambda g: shift(g, 2),
    }
    rows = []
    for name, deform in deformations.items():
        for i in ALL_IDS:
            gt = load_ground_truth(i)
            rows.append({"deformation": name, "image": i, **evaluate(deform(gt), gt)})
    return pd.DataFrame(rows).groupby("deformation", sort=False)[
        ["precision", "recall", "f1", "dice"]].mean().reset_index()


def dataset():
    """Share of vessel pixels (inside FOV and full square) and unbiased centreline widths."""
    rows, all_widths = [], []
    fov_fractions, eroded_fractions, image_fractions = [], [], []
    rim_total = outside_fov_total = skel_outside_m3_total = 0
    for i in ALL_IDS:
        gt = load_ground_truth(i)
        gt_skel = skeletonize(gt)
        m0 = fov_mask(gt.shape, 0)
        m3 = fov_mask(gt.shape, PARAMS.fov_margin)
        widths = vessel_widths(gt, gt_skel)
        frac_fov = float((gt & m0).sum() / m0.sum())
        frac_eroded = float((gt & m3).sum() / m3.sum())
        frac_image = float(gt.mean())
        gt_rim = int((gt & m0 & ~m3).sum())
        gt_out = int((gt & ~m0).sum())
        skel_out = int((gt_skel & ~m3).sum())
        all_widths.append(widths)
        fov_fractions.append(frac_fov)
        eroded_fractions.append(frac_eroded)
        image_fractions.append(frac_image)
        rim_total += gt_rim
        outside_fov_total += gt_out
        skel_outside_m3_total += skel_out
        rows.append({"image": i, "group": group(i), "split": "tune" if i in TUNE_IDS else "test",
                     "vessel fraction": frac_fov, "vessel fraction eroded": frac_eroded,
                     "vessel fraction image": frac_image,
                     "gt px rim": gt_rim, "gt px outside fov": gt_out,
                     "gt skel outside m3": skel_out,
                     "width p5": np.percentile(widths, 5),
                     "width median": np.median(widths), "width p95": np.percentile(widths, 95),
                     "centreline pixels": len(widths)})
    widths = np.concatenate(all_widths)
    rows.append({"image": "all", "group": "", "split": "",
                 "vessel fraction": float(np.mean(fov_fractions)),
                 "vessel fraction eroded": float(np.mean(eroded_fractions)),
                 "vessel fraction image": float(np.mean(image_fractions)),
                 "gt px rim": rim_total, "gt px outside fov": outside_fov_total,
                 "gt skel outside m3": skel_outside_m3_total,
                 "width p5": np.percentile(widths, 5), "width median": np.median(widths),
                 "width p95": np.percentile(widths, 95), "centreline pixels": len(widths)})
    return pd.DataFrame(rows)


def frangi_wide_vessels():
    """Share of the centreline of vessels >= 5 px covered by Frangi, tune images."""
    rows = []
    for sigmas in (FRANGI_SIGMAS, (1, 2, 3, 4, 5, 6)):
        covered = total = 0
        for i in TUNE_IDS:
            image, gt = load_image(i), load_ground_truth(i)
            mask = fov_mask(image.shape, PARAMS.fov_margin)
            response = frangi(image.astype(float) / 255, sigmas=sigmas, black_ridges=True)
            response[~mask] = 0
            seg = rank_threshold(response, mask, FRANGI_KEPT)
            wide = skeletonize(gt) & (vessel_width_map(gt) >= WIDTH_EDGES[4])
            covered += (wide & seg).sum()
            total += wide.sum()
        rows.append({"sigma max": max(sigmas), "wide vessel coverage": covered / total})
    return pd.DataFrame(rows)


def frangi_fairness():
    """Fair Frangi variants sharing the pipeline's pre- and post-processing."""
    tune_imgs = {i: load_image(i) for i in TUNE_IDS}
    tune_gts = {i: load_ground_truth(i) for i in TUNE_IDS}
    tune_skels = {i: skeletonize(g) for i, g in tune_gts.items()}
    tune_masks = {i: fov_mask(im.shape, PARAMS.fov_margin) for i, im in tune_imgs.items()}

    test_imgs = {i: load_image(i) for i in TEST_IDS}
    test_gts = {i: load_ground_truth(i) for i in TEST_IDS}
    test_skels = {i: skeletonize(g) for i, g in test_gts.items()}
    test_masks = {i: fov_mask(im.shape, PARAMS.fov_margin) for i, im in test_imgs.items()}

    raw_tune = {i: frangi_response(tune_imgs[i], tune_masks[i]) for i in TUNE_IDS}
    raw_test = {i: frangi_response(test_imgs[i], test_masks[i]) for i in TEST_IDS}
    med_size = PARAMS.median_size or 3
    med_tune = {i: frangi_response(median_filter(tune_imgs[i], med_size), tune_masks[i])
                for i in TUNE_IDS}
    med_test = {i: frangi_response(median_filter(test_imgs[i], med_size), test_masks[i])
                for i in TEST_IDS}
    min_area = PARAMS.min_area

    def _bin(resp, mask, kept, apply_area):
        seg = rank_threshold(resp, mask, kept)
        return area_opening(seg, min_area) if apply_area and min_area else seg

    def _mean_f1(resps, masks, gts, skels, kept, apply_area):
        return float(np.mean([evaluate(_bin(resps[i], masks[i], kept, apply_area),
                                       gts[i], skels[i])["f1"] for i in resps]))

    best_area = max(FRANGI_KEPT_FRACTIONS,
                    key=lambda k: _mean_f1(raw_tune, tune_masks, tune_gts, tune_skels, k, True))
    best_med_area = max(FRANGI_KEPT_FRACTIONS,
                        key=lambda k: _mean_f1(med_tune, tune_masks, tune_gts, tune_skels, k, True))

    variants = [
        ("Frangi (raw)", raw_tune, raw_test, FRANGI_KEPT, False),
        (f"Frangi + area opening ({min_area} px)", raw_tune, raw_test, FRANGI_KEPT, True),
        (f"Frangi + area opening ({min_area} px, re-tuned)", raw_tune, raw_test, best_area, True),
        (f"Median({med_size}) + Frangi + area opening ({min_area} px, re-tuned)",
         med_tune, med_test, best_med_area, True),
    ]
    rows = []
    for label, r_tune, r_test, kept, apply_area in variants:
        tune_f1 = _mean_f1(r_tune, tune_masks, tune_gts, tune_skels, kept, apply_area)
        test_scores = []
        for i in TEST_IDS:
            seg = _bin(r_test[i], test_masks[i], kept, apply_area)
            s = evaluate(seg, test_gts[i], test_skels[i])
            cov = skeleton_coverage(seg, test_gts[i], test_skels[i])
            test_scores.append({**s, "covered recall": cov,
                                "covered f1": f1_score(s["precision"], cov)})
        df = pd.DataFrame(test_scores)
        rows.append({
            "variant": label, "kept": kept, "tune f1": tune_f1,
            "test precision": df["precision"].mean(), "test recall": df["recall"].mean(),
            "test f1": df["f1"].mean(), "test dice": df["dice"].mean(),
            "test covered recall": df["covered recall"].mean(),
            "test covered f1": df["covered f1"].mean(),
        })
    return pd.DataFrame(rows)


def mean_time(function, repeats):
    function()
    start = time.perf_counter()
    for _ in range(repeats):
        function()
    return (time.perf_counter() - start) / repeats


def runtime():
    """Wall time of segment() on the test images, share of the line openings, and
    pure binary hysteresis by labelling against scikit-image's reconstruction."""
    images = [load_image(i) for i in TEST_IDS]
    seconds = np.mean([mean_time(lambda img=image: segment(img, PARAMS), 3) for image in images])
    image = images[0]
    mask = fov_mask(image.shape, PARAMS.fov_margin)
    denoised = median_filter(image, PARAMS.median_size)
    tophats = [black_tophat(denoised, r) for r in PARAMS.tophat_radii]
    lines = sum(mean_time(lambda t=t: sup_of_line_openings(t, PARAMS.line_length), 3)
                for t in tophats)
    response = vessel_response(image, mask, PARAMS)
    candidates = rank_threshold(response, mask, PARAMS.kept_fraction)
    seeds = rank_threshold(response, mask, PARAMS.seed_fraction)
    seeds_u8 = seeds.astype(np.uint8)
    candidates_u8 = candidates.astype(np.uint8)
    labelling = mean_time(lambda: reconstruct_by_labelling(candidates, seeds), 30)
    total_hyst = mean_time(lambda: hysteresis(response, mask, PARAMS.kept_fraction,
                                              PARAMS.seed_fraction), 30)
    generic = mean_time(lambda: reconstruction(seeds_u8, candidates_u8,
                                               footprint=EIGHT_CONNECTED), 30)
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                             text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        cpu = platform.processor() or platform.machine()
    return pd.DataFrame([{"seconds per image": seconds, "image size": "512 x 512",
                          "line openings share": lines / seconds,
                          "hysteresis labelling ms": labelling * 1000,
                          "hysteresis total ms": total_hyst * 1000,
                          "hysteresis reconstruction ms": generic * 1000,
                          "hysteresis speed-up": generic / labelling,
                          "hysteresis total speed-up": generic / total_hyst,
                          "cpu": cpu, "python": platform.python_version()}])


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    images = {i: load_image(i) for i in TEST_IDS}
    gts = {i: load_ground_truth(i) for i in TEST_IDS}
    mask = fov_mask(images[TEST_IDS[0]].shape, PARAMS.fov_margin)
    pipe_resp = {i: vessel_response(images[i], mask, PARAMS) for i in TEST_IDS}
    frangi_resp = {i: frangi_response(images[i], mask) for i in TEST_IDS}
    segs = {i: {PIPELINE: binarize(pipe_resp[i], mask, PARAMS),
                FRANGI: rank_threshold(frangi_resp[i], mask, FRANGI_KEPT),
                THRESHOLD: threshold_segmentation(images[i], mask, THRESHOLD_T)}
            for i in TEST_IDS}
    f1 = np.mean([evaluate(segs[i][PIPELINE], gts[i])["f1"] for i in TEST_IDS])
    print(f"Pipeline test F1 = {f1:.3f} (results/pipeline/ablation.md: 0.791)")

    width_rows, contrast = [], {k: [] for k in (
        "annotated thin vessel, detected", "annotated thin vessel, missed",
        "detected, not annotated", "background")}
    near = far = tp = 0
    for i in TEST_IDS:
        gt, gt_skel = gts[i], skeletonize(gts[i])
        width_map = vessel_width_map(gt)
        width_class = np.digitize(width_map[gt_skel], WIDTH_EDGES) - 1
        for method, seg in segs[i].items():
            covered = seg[gt_skel]
            for k, label in enumerate(WIDTH_LABELS):
                in_class = width_class == k
                width_rows.append({"method": method, "width": label, "image": i,
                                   "centreline": in_class.sum(), "covered": covered[in_class].sum()})

        seg = segs[i][PIPELINE]
        seg_skel = skeletonize(seg)
        dist_to_gt = ndi.distance_transform_edt(~gt)
        false_pos = seg_skel & ~gt
        near += (false_pos & (dist_to_gt <= NEAR)).sum()
        far += (false_pos & (dist_to_gt > NEAR)).sum()
        tp += (seg_skel & gt).sum()

        local = black_tophat(images[i], 4)
        thin = gt_skel & (width_map < THIN_WIDTH)
        contrast["annotated thin vessel, detected"] += list(local[thin & seg])
        contrast["annotated thin vessel, missed"] += list(local[thin & ~seg])
        contrast["detected, not annotated"] += list(local[false_pos & (dist_to_gt > NEAR)])
        contrast["background"] += list(local[mask & ~seg & (dist_to_gt > 5)])

    widths = pd.DataFrame(width_rows).groupby(["method", "width"], sort=False)[["centreline", "covered"]].sum()
    widths["recall"] = widths.covered / widths.centreline
    widths["share of centreline"] = widths.centreline / widths.centreline.groupby("method").transform("sum")
    widths = widths.reset_index()
    widths.to_csv(RESULTS_DIR / "recall_by_width.csv", index=False, float_format="%.4f")

    contrast_table = pd.DataFrame([{"structure": k, "pixels": len(v), "median": np.median(v),
                                    "q1": np.percentile(v, 25), "q3": np.percentile(v, 75)}
                                   for k, v in contrast.items()])
    contrast_table.to_csv(RESULTS_DIR / "contrast.csv", index=False, float_format="%.1f")

    ratio = PARAMS.seed_fraction / PARAMS.kept_fraction
    curves = []
    for method, responses, segment, values, chosen in (
        (PIPELINE, pipe_resp,
         lambda r, k: binarize(r, mask, replace(PARAMS, kept_fraction=k, seed_fraction=ratio * k)),
         [round(k, 2) for k in np.arange(0.03, 0.305, 0.01)], PARAMS.kept_fraction),
        (FRANGI, frangi_resp, lambda r, k: rank_threshold(r, mask, k),
         [round(k, 2) for k in np.arange(0.02, 0.305, 0.01)], FRANGI_KEPT),
        (THRESHOLD, images, lambda img, t: threshold_segmentation(img, mask, t),
         list(range(30, 165, 5)), THRESHOLD_T),
    ):
        for row in sweep(responses, gts, segment, values):
            curves.append({"method": method, **row, "operating point": row["param"] == chosen})
    pd.DataFrame(curves).to_csv(RESULTS_DIR / "pr_curves.csv", index=False, float_format="%.4f")

    width_md = widths.pivot(index="width", columns="method", values="recall").loc[list(WIDTH_LABELS)]
    share_col = widths[widths.method == PIPELINE].set_index("width")["share of centreline"]
    width_md = width_md[[PIPELINE, FRANGI, THRESHOLD]].map(lambda v: f"{v:.2f}")
    width_md.insert(0, "share of centreline",
                    [f"{v:.3f}" if v < 0.01 else f"{v:.2f}" for v in share_col.loc[list(WIDTH_LABELS)]])
    contrast_md = contrast_table.assign(
        **{"median [q1, q3]": [f"{m:.0f} [{a:.0f}, {b:.0f}]" for m, a, b in
                               contrast_table[["median", "q1", "q3"]].to_numpy()]})[
        ["structure", "pixels", "median [q1, q3]"]]
    pd.DataFrame([{"outside annotation": near + far, "near": near, "far": far,
                   "near share": near / (near + far), "true positives": tp,
                   "precision": tp / (tp + near + far),
                   "tolerant precision": (tp + near) / (tp + near + far), "near distance": NEAR}]
                 ).to_csv(RESULTS_DIR / "false_positives.csv", index=False, float_format="%.4f")
    data = dataset()
    data.to_csv(RESULTS_DIR / "dataset.csv", index=False, float_format="%.4f")
    frangi_wide_vessels().to_csv(RESULTS_DIR / "frangi_wide.csv", index=False, float_format="%.4f")
    fair_frangi = frangi_fairness()
    fair_frangi.to_csv(RESULTS_DIR / "frangi_fair.csv", index=False, float_format="%.4f")
    definitions = recall_definitions(segs, gts)
    definitions.to_csv(RESULTS_DIR / "recall_definitions.csv", index=False, float_format="%.4f")
    sensitivity = metric_sensitivity()
    sensitivity.to_csv(RESULTS_DIR / "metric_sensitivity.csv", index=False, float_format="%.4f")
    timing = runtime()
    timing.to_csv(RESULTS_DIR / "runtime.csv", index=False, float_format="%.3f")

    definitions_md = definitions.groupby("method", sort=False)[
        ["precision", "course recall", "covered recall", "course f1", "covered f1"]].mean()
    definitions_md["length ratio"] = definitions.groupby("method", sort=False)["length ratio"].mean()
    definitions_md = definitions_md.map(lambda v: f"{v:.3f}").reset_index()
    sensitivity_md = sensitivity.assign(**{m: sensitivity[m].map(lambda v: f"{v:.3f}")
                                           for m in ("precision", "recall", "f1", "dice")})
    fair_md = fair_frangi.assign(
        kept=fair_frangi["kept"].map(lambda v: f"{v:.2f}"),
        **{c: fair_frangi[c].map(lambda v: f"{v:.3f}")
           for c in ("tune f1", "test precision", "test recall", "test f1",
                     "test dice", "test covered f1")},
    )[["variant", "kept", "tune f1", "test precision", "test recall", "test f1",
       "test dice", "test covered f1"]]
    pooled_data = data[data.image == "all"].iloc[0]
    precision = tp / (tp + near + far)
    (RESULTS_DIR / "errors.md").write_text(
        "# Error analysis (test images)\n\n"
        "## Dataset vessel fraction (all 10 annotations)\n\n"
        f"- Inside the circular FOV: {pooled_data['vessel fraction']:.1%} "
        f"(eroded FOV, margin {PARAMS.fov_margin} px: {pooled_data['vessel fraction eroded']:.1%}; "
        f"full 512 × 512 square: {pooled_data['vessel fraction image']:.1%}).\n"
        f"- Annotated pixels in the {PARAMS.fov_margin} px eroded rim: {int(pooled_data['gt px rim'])} "
        f"(outside the FOV disk: {int(pooled_data['gt px outside fov'])}); "
        f"annotated skeleton pixels outside the eroded FOV: {int(pooled_data['gt skel outside m3'])} "
        f"({pooled_data['gt skel outside m3'] / pooled_data['centreline pixels']:.2%}).\n"
        f"- Unbiased centreline width (2×-upsampled EDT): "
        f"median {pooled_data['width median']:.1f} px "
        f"(5th–95th percentile: {pooled_data['width p5']:.1f}–{pooled_data['width p95']:.1f} px).\n\n"
        "## Recall by annotated vessel width\n\n"
        "Share of the annotated centreline covered by each method, pooled over the\n"
        "test images; width is measured on the annotation via a 2×-upsampled Euclidean\n"
        "distance transform (free of the even/odd parity bias of 2·edt − 1).\n\n"
        f"{to_markdown(width_md.reset_index())}\n\n"
        "## Fair Frangi variants (shared pre-/post-processing)\n\n"
        f"{to_markdown(fair_md)}\n\n"
        "## False positives of the pipeline\n\n"
        f"- {near + far} predicted centreline pixels fall outside the annotation;\n"
        f"  {near / (near + far):.0%} lie within {NEAR} px of an annotated vessel (alignment\n"
        f"  or width errors), {far / (near + far):.0%} further away (structures absent from\n"
        "  the annotation).\n"
        f"- Precision is {precision:.3f}; counting the near ones as correct would give\n"
        f"  {(tp + near) / (tp + near + far):.3f}.\n\n"
        "## Local contrast\n\n"
        "Black top-hat of the raw image (disk radius 4), in gray levels, at\n"
        "centreline pixels of each kind of structure. Thin vessels are 1 to 2 px wide.\n\n"
        f"{to_markdown(contrast_md)}\n\n"
        "## Two definitions of recall\n\n"
        "The course recall is TP / (TP + FN) with TP counted on the predicted skeleton\n"
        "and FN on the annotated one. The covered recall is the share of the annotated\n"
        "skeleton inside the prediction. Length ratio: predicted skeleton inside the\n"
        "annotation over annotated skeleton inside the prediction (mean over images).\n\n"
        f"{to_markdown(definitions_md)}\n\n"
        "## Sensitivity of the metric\n\n"
        "Each annotation, deformed, scored against itself; mean over the 10 images.\n\n"
        f"{to_markdown(sensitivity_md)}\n\n"
        "## Run time\n\n"
        f"segment() takes {timing['seconds per image'].item():.2f} s per 512 x 512 image "
        f"({timing['cpu'].item()}, Python {timing['python'].item()}). "
        f"Pure binary hysteresis by connected-component labelling takes "
        f"{timing['hysteresis labelling ms'].item():.2f} ms vs "
        f"{timing['hysteresis reconstruction ms'].item():.2f} ms for "
        f"skimage.morphology.reconstruction ({timing['hysteresis speed-up'].item():.1f}× faster; "
        f"{timing['hysteresis total speed-up'].item():.1f}× including quantile thresholding at "
        f"{timing['hysteresis total ms'].item():.2f} ms).\n",
        encoding="utf-8",
    )
    print((RESULTS_DIR / "errors.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
