# Reliability completion attempt: 2026-12-21

This records the initial preparation attempt. The subsequent autonomous
[experimental follow-up](reliability_experimental_20261221.md) acquired public
SCIN cases and completed a separate source holdout and fixed-geometry comparison.
Those later results do not establish qualified clinical/ROI validation.

The maintainer confirmed that qualified reviewer annotations and rights-cleared
independent case/ROI data do not currently exist. Qualified review, independent
threshold validation and sealed confirmation remain blocked by those inputs.
No review has been certified and no independent data support is claimed.

A full provisional real-data model comparison was started using the preserved
Phase 3 protocol, all three seeds, 27 recipes, both geometries and original
unadjudicated TRAIN labels:

```powershell
.venv/Scripts/python.exe -u scripts/train_reliability.py --frozen outputs/results/reliability/phase3/protocol --destination outputs/results/reliability/phase4/real_comparison_20261221
```

The [saved intent](../outputs/results/reliability/phase4/real_comparison_20261221_intent.json)
records 7,792 training images, 647 connected groups and an estimated 2,283–2,580
estimator fits. An intent is not evidence of a completed comparison. Completion
requires the run's `report.json` and offline round-tripped `candidate.joblib`.
Absent these artifacts, do not report a GATE-003 result. This run neither validates
thresholds nor promotes a model; qualified review remains pending even if fitting
finishes. No historical or sealed evaluation has been requested in this attempt.

The [review handoff](../docs/reliability_review/README.md) links the existing
30-group review gallery/queue and provides blank compatible metadata and ROI
templates. It describes the inputs needed to finish the remaining validation.

## Public source screening

The following public listings were checked on 2026-12-21:

- [Maheshwariss HAIR AND SCALP](https://universe.roboflow.com/maheshwariss-workspace-nn7d1/hair-and-scalp-w3ih8)
  lists CC BY 4.0, 4,800 images, and four labels: Contact Dermatitis,
  Hair-and-Scalp-Diseases-MPB-, Lichen-Planus and Psoriasis. The overview has no
  project description. Its listing does not establish qualified case identities,
  adjudication or independence from the existing corpus.
- [Litmers scalp](https://universe.roboflow.com/litmers-cwywf/scalp-bo6xy)
  lists CC BY 4.0 and 37 images with descriptive scalp labels including Healthy
  Scalp, Dry_surface, Oily and Redness. These labels do not establish the ten
  target diagnoses. The overview has no project description or verified
  independent-case support.

Neither listing alone qualifies as the required independent positive/negative
and ROI confirmation set. No images were acquired, no credentials were used and
the qualified-support inventory remains zero. Source-specific rights, mapping,
case provenance, overlap auditing and qualified review remain necessary before
these sources can contribute to the stated gates.

## Verification during this attempt

`tests/test_reliability_training.py`, `tests/test_reliability_policy.py` and
`tests/test_reliability_release.py`: **58 passed, 1 optional model integration
test skipped** in 80.84 seconds. These are software checks, not evidence that the
new full real-data comparison or independent validation finished. Template headers
were checked against supported ingestion/ROI schemas; the preserved protocol
digest verified; `git diff --check` passed.

At the time of this December 21 handoff, the comparison was still computing its scoped TRAIN
embeddings, with checkpoints saved through at least 5,888 of 7,792 center-crop
images. The comparison had not yet produced `report.json` or `candidate.joblib`.
The live command session continues after this handoff; no completion or accuracy
claim is made here. A completed report, if subsequently produced, must still
retain the pending-review and independent-data limitations.
