# Qualified review and independent-data handoff

Prepared 2026-12-21. The maintainer confirmed that completed qualified reviews
and independent case/ROI data do not currently exist. This handoff is preparation;
it does not establish clinical labels or independent performance.

## Review the existing training groups

Open [the 30-group telogen review gallery](../../outputs/results/reliability/phase3/training_review/telogen_review.html)
and [the training-only error gallery](../../outputs/results/reliability/phase3/training_review/gallery.html).
Use [the existing review queue](../../data/manifests/reliability_label_review.csv).
Keep a private working copy under `data/manifests/external_review/`.

A qualified human reviewer must inspect every group and record duplicate-grouping
decisions, image suitability, label ambiguity, a decision and reason, their name,
review date, and annotation provenance. State relevant review qualifications in
an accompanying record. Model predictions and folder names cannot adjudicate
labels. If a label cannot be supported from the available evidence, record that
uncertainty. Do not manufacture a diagnosis or patient identity from an image.

Keep the original queue, labels, memberships and frozen protocol unchanged.
If review requires exclusions, relabeling or grouping changes, document them and
create a new versioned development protocol before fitting; do not patch an
already frozen experiment. Existing provisional runs retain their original labels.

## Collect independent cases and ROI annotations

The [acquisition inventory](../../data/manifests/reliability_acquisition_support.csv)
lists the targets and actual qualified support. Targets are 30 positive cases per
class for external development and 50 per class for sealed confirmation, plus
100 healthy and 100 non-scalp/unsupported cases in each role. These targets are
not achieved counts or a power calculation. Include supported full-image and ROI
domains; repeated crops and augmentations do not add independent cases.

Keep rights-cleared images in separate source directories under `data/raw/`.
Record source/version, rights and attribution, case/subject/session linkage when
known, and reviewer provenance. Use pseudonymous IDs and keep identifying data
out of Git. Leave unknown identity unknown; unverified independence cannot be
reported as confirmed independent subject support.

Use `external_metadata_template.csv` for each source. Its headers are accepted
by `scripts/ingest_external_dataset.py`. `relative_path` is relative to that source's
image root. `requested_role` is `external_development` or `sealed_confirmation`;
related subjects, copies and crops must share one role. For negatives,
`negative_kind` is `healthy`, `non_scalp`, or `unsupported_condition`.
ROI `bbox_xyxy` is JSON `[x0,y0,x1,y1]` in native EXIF-corrected pixels with exclusive
maxima. ROI support requires `review_status=qualified_reviewed`, `reviewer` and
`annotation_provenance`. Do not prefill review status before review is complete.

Create a source-specific JSON mapping of raw folder labels to supported classes
only after qualified mapping review. Unmapped labels remain unsupported/OOD.
Ingest with the command in [development workflows](../development_workflows.md#phase-3-reliability-evaluation),
including reference manifests for every previously ingested external source.
The ingestion audit checks copies against all primary splits and quarantines
overlap. Supplement this with verified case/source linkage; deduplication alone
does not prove patient independence. Assign roles before any candidate scoring.

For TRAIN-only geometry probes use `training_roi_template.csv`: `image_id` must
belong to the frozen training set; `roi_xyxy` and `lesion_xyxy` are native JSON
rectangles, and the lesion rectangle must lie inside the ROI. A qualified reviewer
must supply the annotations and provenance. These training probes do not replace
independent external ROI confirmation.

## Complete comparisons and validation in order

1. Complete and resolve review; freeze any necessary new development protocol.
2. Run the full three-seed nested model comparison. A provisional run on original
   unadjudicated labels cannot close the review dependency or establish an
   independently validated improvement.
3. Develop thresholds, score-family selection and OOD cutoffs on external
   development only. Missing positive or realistic negative domain support leaves
   that domain unavailable. Preserve threshold curves, disabled classes and coverage.
4. Freeze the candidate, policy, enabled classes, preprocessing, artifact identity
   and role digests. Create the release role manifests as described in
   [development workflows](../development_workflows.md#phase-6-validation-and-release).
5. Run candidate-bound correctness checks, then historical regression and sealed
   confirmation once through the release evaluator. Keep confirmation images and
   labels out of training, threshold selection, error galleries and development
   review. Retain all failed/inconclusive gates and the one-use evaluation registry.
6. Promote only if the required gates pass. A failed confirmation requires a new
   development cycle and newly acquired confirmation data.

No reviewer has been contacted and no data collection has been commissioned by
creating this handoff. The active v3 artifact remains selected.
