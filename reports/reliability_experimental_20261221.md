# Experimental reliability work: 2026-12-21

This is a separate source-specific experiment using the preserved active v3
model. It does not replace the original reliability protocol or relax its gates.
No model promotion is performed. The maintainer authorized autonomous
experimental work without supplying new reviewer annotations or case data.

## Acquired source data

Downloaded SCIN metadata, its original data-use license and schema, and one image
from each of 242 selected source cases (305,749,924 image bytes):

| Experimental scope | Source cases |
|---|---:|
| Self-reported arm/leg site, without reported head/neck involvement | 200 |
| Head/neck proxy: contact dermatitis source labels | 16 |
| Head/neck proxy: folliculitis source label | 15 |
| Head/neck proxy: psoriasis source label | 6 |
| Head/neck proxy: seborrheic dermatitis source label | 5 |

Source: [Google SCIN](https://github.com/google-research-datasets/scin),
[schema](https://github.com/google-research-datasets/scin/blob/main/dataset_schema.md),
[SCIN Data Use License](https://github.com/google-research-datasets/scin/blob/main/LICENSE).
SCIN provides dermatologist differential labels and source case IDs. These are
not confirmed clinical diagnoses or verified unique patients. Anatomy here comes
from source self-reports. Head/neck does not establish scalp anatomy. Self-reported
`LOOKS_HEALTHY` cases are not treated as healthy negatives.

The acquisition protocol was saved before downloading or scoring selected images.
It selects all head/neck cases with a unique top weighted label of at least 0.6
in the declared four-class mapping and 200 deterministically hash-ordered limb
cases. This weight is a source differential-label weight, not model confidence
or clinical certainty. Ambiguous/broad labels, including generic tinea and
lichen-planus/lichenoid-eruption, are not coerced into scalp classes.

Files with case IDs and images remain in ignored `data/raw/scin/`,
`data/manifests/external_scin_experimental_v1/` and
`outputs/results/reliability/scin/external_*/`. No identifying attributes are
used for model selection, and no attempt is made to identify contributors.

## Experimental procedure

`scripts/experimental_scin_study.py` implements acquisition, source-aware audit,
development-only threshold selection and a one-use source holdout. The audit
checks exact/dihedral near-copy overlap against every primary image, uses
thumbnail/ORB verification, connects supplied source case/copy identities and
assigns roles before scoring. Existing overlap is quarantined.

Two declared score families are compared on external development only: active
legacy match percentiles and the saved head's uncalibrated dataset-label
probabilities. Per-class thresholds require precision >=0.80, FPR <=0.10 and
at least five accepted development groups. Similarity cutoffs maximize positive
proxy retention subject to non-scalp false reports <=0.10. This restricted OOD
experiment has no healthy-scalp support and cannot satisfy the original OOD gate.

The selected family, complete curves, disabled classes, policy and source/code/
model identities are saved before holdout pixels are scored. Exclusive per-case
and per-content claims prevent repeating this experiment's holdout through renamed
inventories. Errors remain in reported metric denominators. Whole-group bootstrap
intervals use 2,000 replicates, with unsupported intervals left undefined.

Central 75% crops of the holdout images stress-test geometry using the same
frozen full-image experimental policy. They are labeled mechanical crop stress
probes throughout. They are not reviewed lesion ROIs or validated public ROI
predictions. A real development image checks batched score equivalence with
`app.engine.classify`. These checks do not constitute a formal release attestation.

Commands:

```powershell
.venv/Scripts/python.exe -u scripts/experimental_scin_study.py acquire
.venv/Scripts/python.exe -u scripts/experimental_scin_study.py audit
.venv/Scripts/python.exe -u scripts/experimental_scin_study.py evaluate
```

Each destination is exclusive. Never delete holdout registry claims to rerun.

## Primary review and model comparisons

An automated technical review of the 30 frozen training telogen-effluvium groups
found zero mixed-label groups, zero unreadable images and zero images below the
classification minimum in the preserved audit. Results are saved in ignored
`data/manifests/external_primary_technical_review_v1/`. Original labels and review
fields remain unchanged; completed qualified clinical reviews remain zero.

The original full three-seed/27-recipe nested comparison was started separately at
`outputs/results/reliability/phase4/real_comparison_20261221/`. Both TRAIN-scoped
embedding geometries completed. Partial prediction files are not a completed
candidate comparison or an accuracy-improvement claim.

A separate fixed-recipe comparison completed 30 real-data fits in 271.15 seconds:
five grouped TRAIN outer folds, three seeds and two geometries, with the same
predeclared logistic-regression C=0.03/image-class-balanced recipe in every fit.
It performs no hyperparameter selection or calibration. See the
[complete comparison report](../outputs/results/reliability/phase4/fixed_geometry_20261221/report.json).

| Seed | Center-crop group macro-F1 | Letterbox group macro-F1 | Difference | Paired group-bootstrap 95% interval |
|---|---:|---:|---:|---|
| 17 | 0.7142 | 0.7213 | +0.0071 | [-0.0206, +0.0364] |
| 42 | 0.7055 | 0.7216 | +0.0160 | [-0.0131, +0.0454] |
| 73 | 0.7257 | 0.7494 | +0.0237 | [-0.0052, +0.0531] |

Mean difference is +0.0156. All intervals include zero, and the mean gain is below
the original +0.03 proposal. This comparison does not establish improvement.
These are TRAIN outer-CV, equal-group-weighted argmax results; they must not be
compared directly with the exposed image-level historical test score or deployed
selective accuracy. No historical or original release confirmation set was scored.
The active model is retained. The fixed comparison does not substitute for the
full nested calibrated-candidate experiment required by the original GATE-003.

## Verification and remaining limits

Nine focused tests passed, covering source ambiguity/anatomy selection,
deterministic selection, exact mechanical crops, holdout content/case reuse,
rejection of holdout threshold selection, failure-inclusive coverage and a Wilson
interval supplement for zero observed false reports. Fixed-comparison checks cover
compressed paired bootstrap equivalence
with explicit whole-group resampling, duplicate-variant weight invariance and
rejection of changed evaluation membership. Ruff passed for both scripts/tests.

The original requirements for qualified primary-label review, confirmed scalp
positives across all ten classes, genuine healthy scalp negatives, qualified ROI
annotations, sufficient independent support and release-gated confirmation remain
distinct from this experimental source benchmark. Their completion is not claimed.

The source audit completed against all 12,000 primary reference images: 120
development cases, 122 holdout cases, zero detected primary overlaps. This
copy/source-case audit does not certify distinct patients.

## Completed source holdout results

The frozen-policy evaluation completed once. Its 122 held-out case/copy groups
contain 101 self-reported limb-site negatives and 21 head/neck positive proxies
(8 contact dermatitis, 7 folliculitis, 3 seborrheic dermatitis, 3 psoriasis).
No input eligibility failures occurred. Frozen source, model, policy and code
identities and the one-use confirmation claim are retained in
`outputs/results/reliability/scin/external_evaluation_v1/`.

Neither score family found an enabled class satisfying all development
constraints. The declared tie-break selected the uncalibrated head family;
this is an unsupported, all-abstaining experimental policy, not a successful
reporting policy.

| Full-image holdout result | Active legacy policy | Selected experimental policy |
|---|---:|---:|
| Cases receiving a condition report | 18/122 | 0/122 |
| Overall coverage | 14.75% | 0% |
| Positive-proxy cases receiving a report | 1/21 | 0/21 |
| Correct positive-proxy condition reports | 1 | 0 |
| Selective accuracy against proxy labels | 1/18 = 5.56% | Undefined: no reports |
| Non-scalp cases receiving any condition report | 17/101 = 16.83% | 0/101 = 0% |
| Non-scalp group-level Wilson 95% interval | [10.78%, 25.31%] | [0%, 3.66%] |

Intervals assume independent connected source case/copy components, not verified
patients. The active model's observed non-scalp false-report rate exceeds the
proposed 10% engineering target on this particular source slice. Abstaining on
every case does not demonstrate a useful improvement: the new policy has zero
coverage and undefined selective accuracy. It cannot pass the original coverage
or release requirements. These proxy-label results are not clinical accuracy.

Both frozen experimental families also produced zero reports on mechanical
holdout crops. Exploratory head-argmax diagnostics, computed after policy freeze
without changing any thresholds, show 65/122 (53.28%) full-image/crop label
agreement. This mixed-domain set includes 101 negative cases, so that diagnostic
does not establish scalp-lesion ROI accuracy. The full-image and crop head each
matched 5/21 (23.81%) positive-proxy source labels. There are still no qualified
lesion annotations or independently validated healthy-scalp results.

The acquisition source snapshot was recovered byte-for-byte against its saved
pre-download hash. Evaluation preserves its own source snapshot; model, inventory,
acquisition protocol and frozen-policy hashes are bound into the confirmation
claim. The saved batched scoring check agrees with the app classification path.
Source case/content registry claims remain consumed and must not be deleted to
try another model on this holdout.

No new active-model pointer or v4 deployment bundle was created. The original
clinical review, all-ten-class support, genuine healthy-scalp/qualified-ROI
validation and formal release confirmation remain incomplete. This completed
experimental source study records failed support rather than claiming validation.

Subsequent [augmentation benchmark](augmentation_benchmark_20261221.md): 3,000
transformed inputs from 250 originals in 249 groups were evaluated with the same
frozen model and thresholds. It provides historical-representative label
agreement, decision coverage, SCIN false-report rates, grouped uncertainty and
standalone chart/CSV exports. It is an exposed-data robustness study and does
not consume or establish another independent confirmation set.
