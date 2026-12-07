# Error analysis (test images)

## Dataset vessel fraction (all 10 annotations)

- Inside the circular FOV: 12.8% (eroded FOV, margin 3 px: 13.0%; full 512 × 512 square: 10.1%).
- Annotated pixels in the 3 px eroded rim: 1488 (outside the FOV disk: 103); annotated skeleton pixels outside the eroded FOV: 273 (0.44%).
- Unbiased centreline width (2×-upsampled EDT): median 3.6 px (5th–95th percentile: 2.0–6.3 px).

## Recall by annotated vessel width

Share of the annotated centreline covered by each method, pooled over the
test images; width is measured on the annotation via a 2×-upsampled Euclidean
distance transform (free of the even/odd parity bias of 2·edt − 1).

| width | share of centreline | Morphological pipeline | Frangi vesselness | Global threshold |
|---|---|---|---|---|
| 1 px | 0.004 | 0.47 | 0.36 | 0.26 |
| 2 px | 0.19 | 0.53 | 0.47 | 0.37 |
| 3 px | 0.21 | 0.70 | 0.58 | 0.58 |
| 4 px | 0.35 | 0.84 | 0.64 | 0.70 |
| ≥ 5 px | 0.24 | 0.92 | 0.54 | 0.71 |

## Fair Frangi variants (shared pre-/post-processing)

| variant | kept | tune f1 | test precision | test recall | test f1 | test dice | test covered f1 |
|---|---|---|---|---|---|---|---|
| Frangi (raw) | 0.07 | 0.598 | 0.643 | 0.647 | 0.641 | 0.528 | 0.601 |
| Frangi + area opening (50 px) | 0.07 | 0.590 | 0.903 | 0.533 | 0.669 | 0.510 | 0.610 |
| Frangi + area opening (50 px, re-tuned) | 0.13 | 0.675 | 0.772 | 0.715 | 0.741 | 0.640 | 0.719 |
| Median(3) + Frangi + area opening (50 px, re-tuned) | 0.12 | 0.715 | 0.804 | 0.729 | 0.763 | 0.682 | 0.752 |

## False positives of the pipeline

- 5588 predicted centreline pixels fall outside the annotation;
  23% lie within 2 px of an annotated vessel (alignment
  or width errors), 77% further away (structures absent from
  the annotation).
- Precision is 0.807; counting the near ones as correct would give
  0.851.

## Local contrast

Black top-hat of the raw image (disk radius 4), in gray levels, at
centreline pixels of each kind of structure. Thin vessels are 1 to 2 px wide.

| structure | pixels | median [q1, q3] |
|---|---|---|
| annotated thin vessel, detected | 3025 | 20 [15, 27] |
| annotated thin vessel, missed | 2673 | 9 [5, 14] |
| detected, not annotated | 4329 | 13 [10, 18] |
| background | 590815 | 3 [1, 6] |

## Two definitions of recall

The course recall is TP / (TP + FN) with TP counted on the predicted skeleton
and FN on the annotated one. The covered recall is the share of the annotated
skeleton inside the prediction. Length ratio: predicted skeleton inside the
annotation over annotated skeleton inside the prediction (mean over images).

| method | precision | course recall | covered recall | course f1 | covered f1 | length ratio |
|---|---|---|---|---|---|---|
| Morphological pipeline | 0.807 | 0.782 | 0.776 | 0.791 | 0.788 | 1.039 |
| Frangi vesselness | 0.643 | 0.647 | 0.571 | 0.641 | 0.601 | 1.381 |
| Global threshold | 0.299 | 0.566 | 0.623 | 0.382 | 0.395 | 0.790 |

## Sensitivity of the metric

Each annotation, deformed, scored against itself; mean over the 10 images.

| deformation | precision | recall | f1 | dice |
|---|---|---|---|---|
| annotation itself | 1.000 | 1.000 | 1.000 | 1.000 |
| dilated by 1 px | 0.984 | 1.000 | 0.992 | 0.816 |
| dilated by 2 px | 0.961 | 1.000 | 0.980 | 0.693 |
| dilated by 4 px | 0.889 | 1.000 | 0.941 | 0.529 |
| eroded by 1 px | 1.000 | 0.861 | 0.924 | 0.705 |
| shifted by 1 px | 0.989 | 0.937 | 0.962 | 0.844 |
| shifted by 2 px | 0.787 | 0.752 | 0.769 | 0.695 |

## Run time

segment() takes 0.66 s per 512 x 512 image (Apple M1 Max, Python 3.11.15). Pure binary hysteresis by connected-component labelling takes 1.59 ms vs 30.18 ms for skimage.morphology.reconstruction (18.9× faster; 8.7× including quantile thresholding at 3.46 ms).
