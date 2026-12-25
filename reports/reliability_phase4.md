# Phase 4 reliability implementation

Implemented 2026-12-20. The bounded frozen-feature experiment software is available.
Full real-data candidate training and a measured GATE-003 result remain pending
the qualified review dependency in TASK-014. No active bundle, threshold, split,
policy or historical-test evidence was replaced. There is no measured accuracy
improvement to report from this implementation.

## Experiment contract

`scripts/train_reliability.py` loads the immutable Phase 3 protocol and verifies
membership/fold digests. The default grid contains 27 recipes: logistic-regression
C values 0.003/0.01/0.03/0.1/0.3/1.0 and LinearSVC C values 0.01/0.1/1.0,
each with the three preregistered weighting modes. All declared seeds run.
Equal-group and equal-class/equal-group weights are computed afresh within each
estimator-fit subset and normalized to mean one. The scaler and estimator both
receive explicit weights. The matched baseline retains uniform scaler weights
and image-class-balanced head weights, matching the Phase 3 gallery recipe.

Five frozen outer training folds evaluate procedures selected using three inner
folds. All candidate inner/outer predictions, group IDs and seeds are saved.
Selection uses mean inner-fold group-weighted macro-F1, lower worst-class FPR,
lower warm prediction latency, then experiment ID. Timing is measured and may
vary between runs; latency only breaks exact metric ties.

The head/weighting family is selected on center-crop inner results; C is retuned
inside that family for each geometry using the same folds. Geometry is selected
inside each outer training subset. Both geometries are also evaluated separately
on its untouched outer fold, with and without sigmoid calibration. Final recipe
selection repeats the same family-then-geometry procedure on training-only CV
across the declared seeds; outer predictions do not select the final recipe.

`mobilenet_v2_letterbox_224_v1` preserves the whole image field and uses ImageNet
mean padding. Center-crop preprocessing is unchanged. Geometry and exact TRAIN
ID scope produce separate cache filenames and metadata; image-content changes
invalidate their entries. Validation/test images are excluded even from hashing.
Backbone weights remain local, hash checked, and frozen.

Sigmoid `CalibratedClassifierCV` ensembles use three explicitly precomputed
group-disjoint splits inside the current outer-training subset. Their scalers
and heads fit only estimator-fit groups; calibrators fit the excluded groups.
The calibrator receives equal-group weights, while the head recomputes its own
declared weighting recipe on its estimator-fit subset. Final fitting uses the
same recipe on TRAIN only. Validation is reserved for Phase 5 policy development.

Reports compare group-weighted log loss, sum-over-classes multiclass Brier score,
and fixed-bin one-vs-rest reliability diagrams. Uncalibrated SVC decision scores
are explicitly excluded from probability metrics. Paired group-bootstrap
intervals compare the nested calibrated procedure against the matched frozen
baseline; undefined intervals fail the gate. The conservative gate requires
mean gain >=0.03 and positive interval lower endpoints in every seed. Per-candidate
outer scores are exploratory outputs, not hyperparameter-selection inputs.

`candidate.joblib` has a separate research-only artifact type and no policy;
it cannot masquerade as a runtime v3/v4 bundle. Loading and prediction equality
are checked offline before completing the run. Active resources are never opened
for writing. A failed gate records `inconclusive_retain_frozen_baseline`.

## Remaining experimental work

Qualified review of the 30 telogen-effluvium groups remains pending. A real-data
preparation records 7,792 TRAIN images in 647 connected groups, the original
protocol digest and local software/weight identities under
`outputs/results/reliability/phase4/preparation_final_intent.json`. Preparation performs no model fitting.
The full default sequence requires approximately 2,283–2,580 estimator fits,
depending on which family wins inside each fold, plus letterbox embedding
computation. No full real-data runtime or outcome is asserted.

`--reviewed-rois` implements held-outer-group full-image/ROI consistency, mild
lighting, blur, border-occlusion and human-annotated lesion-rectangle retention
probes for both geometries. The input schema and commands are in `HOW_TO_RUN.md`.
Only qualified, provenance-bearing annotations of frozen TRAIN IDs are allowed.
No such annotations have been supplied, so real-image visibility/stress outcomes
are pending; synthetic geometry tests do not establish clinical visibility.

TASK-022 is optional and remains deferred: the frozen candidate gate has not been
measured and no separate fine-tuning compute budget has been recorded. There is
no larger-network or ensemble search fallback. Independent confirmation and
model promotion remain Phase 6 work.

## Verification

Tests exercise the reduced-grid experiment end to end across all three seeds,
including every candidate's inner/outer records, nested selections, calibration
group isolation, probability metrics, offline serialization, a failed gate,
cache separation and rejection of non-TRAIN features. Synthetic scores validate
algorithms only. Real-model integration checks preserve the existing runtime.

Verification: the full offline suite passed with **250 tests**, including both
geometries on the real local frozen backbone, model integration and Streamlit
runtime checks. Ruff passed for all Phase 4 code/tests. Synthetic experiment
tests also verify the final candidate metadata and offline serialization.

Verification commands:

```powershell
.venv/Scripts/python.exe -m pytest --run-model-integration --basetemp=.pytest-phase4-verified
.venv/Scripts/python.exe -m ruff check scripts/train_reliability.py scripts/embed_dataset.py src/scalptrack/reliability_training.py src/scalptrack/reliability_probes.py src/scalptrack/deep.py tests/test_reliability_training.py tests/test_embedding_cache.py
```
