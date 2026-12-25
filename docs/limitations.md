# Limitations, assumptions and incomplete work

## 1. Dataset and classification

The latest audit found 235 photo groups across 12,000 files. Sixty-eight groups crossed the historical split boundaries. Excluding two conflicting groups left 11,585 images in 233 groups. Candidate retrieval and geometric verification can miss copies, and patient identities remain unknown.

On the regrouped holdout, top-label macro-F1 was 0.4355 for the center-crop baseline and 0.5008 for the experimental blend. The interval for the paired improvement was +0.0165 to +0.1239. Each class had only two to six groups. The labels come from publisher folders. External performance and reporting coverage for this blend remain unmeasured. [Results](../reports/corpus_regroup/results.md)

The deployed v3 model reports a condition only when exactly one full-image condition passes its research thresholds and eligibility checks. Healthy reporting is disabled. Historical head accuracy and earlier reporting policies use different splits or outcomes.

## 2. Measurements

* Counts are **exploratory**. `reference_line_crossings` and `isolated_strand_candidates` are verified
  only on synthetic fixtures. They are not follicle counts, and density per cm² is unavailable.
* Known failure modes are demonstrated, not hidden: crossing or touching shafts merge into one component,
  fragmented masks over-count, curling shafts cross the line several times, and a line can fall into a
  mask gap. Shafts closer than the 2 px merge gap are merged on the line.
* Adaptive thresholding creates dark halos around bright flakes. Components that are both compact
  (elongation < 3) and short (skeleton < 40 px) are excluded as non-shaft. This rule also removes
  genuinely short, compact hair fragments, and it was tuned on synthetic images.
* Width is an **apparent 2-D width in native pixels**. The estimator offset (0, the spec's plain
  `2·d`) was selected by lowest MAE on synthetic fixtures. A width-parity and orientation bias of up to
  1 px remains. The result depends on the threshold method and its parameters.
* **Micrometres are never produced** without a documented scale and its provenance. The linked data
  supplies no scale.
* The hair-mask parameters (adaptive Gaussian, block 15, C 8, closing 3) were selected on synthetic
  3–4 px shafts. Real close-ups with wider shafts need re-selection on development images, with a block
  of at least about 3× the apparent shaft width.
* The blur gate (Laplacian variance ≥ 60) is empirical. Image noise inflates it, so blurred but noisy
  images can pass. This was shown in notebook 04.

## 3. Segmentation

* No ground-truth masks exist for public images. Real overlays are qualitative. Precision/recall is
  reported only against synthetic truth.
* Global dark thresholds fail on shadows and light/grey hair. Brightness-based flake candidates fire on
  glare and on bright noise. Coverage fractions are pixel-area descriptors, not clinical dandruff
  percentages.

## 4. Stereo / 3-D

* **Real scalp 3-D is unavailable.** There is no verified stereo pair or calibration in the linked data.
  The Lab 8 demonstration uses a synthetic, perfectly rectified scene. Faculty acceptance of
  synthetic-only coverage is unconfirmed.
* The real-pair path (`stereo.rectify_pair` with `cv2.stereoRectify`) is implemented but has not been
  exercised on real calibrated images.
* Depth error grows roughly with Z², and the evaluation reports coverage next to error.

## 5. Haar / ROI

* The saved face-search summary reports zero scanned images. It cannot establish positive detection performance on the current local corpus.
* The upper-head crop is a heuristic proposal that always needs manual confirmation.

## 6. Environment

* The current offline runtime was verified on Windows with Python 3.11.9 and CPU inference. Dependency constraints are in `pyproject.toml`.
  `opencv-python-headless` must stay below 5, because OpenCV 5 removed `CascadeClassifier` from the main
  wheel.
* Notebook widgets are skipped during headless execution (`scripts/run_notebooks.py`) and work in an
  interactive Jupyter session. The interactive widget path was not exercised in this environment.
* RandomForest is seeded. The default configuration uses one worker (`classification.rf_n_jobs: 1`).

## 7. Out of scope (per the specification)

Scalp health index, treatment or serum recommendations, longitudinal tracking, general skin analysis and
cloud hosting. (A local Streamlit frontend was added later, in `app/`.)
