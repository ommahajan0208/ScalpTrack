# Phase 3 reliability implementation

Implemented 2026-12-20. This phase establishes controlled research evaluation and an auditable data program. It does not establish clinical performance or independent generalization, replace the active model, adjudicate folder labels, or acquire new images.

This report records the original Phase 3 behavior. Its historical reporting metrics predate singleton abstention in the active app. Use the [regrouped evaluation](corpus_regroup/results.md) for the latest internal model comparison.

## Frozen protocol and local artifacts

- Protocol: `configs/reliability.yaml`; frozen copy and digest: `outputs/results/reliability/phase3/protocol/protocol.json`.
- Frozen memberships and original split: `outputs/results/reliability/phase3/protocol/memberships.csv` and `original_splits.csv`.
- All 15 outer folds (five folds for seeds 17, 42, 73), each with three inner folds: `outputs/results/reliability/phase3/protocol/folds.csv`. Every class occurs on both sides of every boundary; copy/known identity links cannot cross boundaries. Unsupported support fails before fitting, reduces fold counts deterministically where possible, and receives an explicit unsupported status.
- Training-only fixed-head OOF predictions and development gallery: `outputs/results/reliability/phase3/training_review/`. The predeclared head is standardized logistic regression, C=0.03, balanced image-class weighting, seed 17. Scalers and heads are fitted exclusively inside each outer training subset. Frozen local embeddings are checked against content/preprocessing before reuse. This is a development error gallery, not Phase 4 nested model selection or an improvement claim.
- Source inventory: `data/manifests/reliability_source_inventory.csv`; actual local support: `outputs/results/reliability/phase3/local_support.csv`; external acquisition goals and shortfalls: `data/manifests/reliability_acquisition_support.csv`.

The protocol digest is `e67c7b5235406b60cd4dbe25e8f5df526487a8cbe5a360a73a9b39e8a2027f91`. The preserved split SHA-256 is `bf7aa81cb9b6d84a6bb35826c9a9ad9bd677ead7a1a1f07d18485b54bca4e77b`.

## Deployed-policy baseline

Raw per-image scores and traces are under `outputs/results/reliability/phase3/historical_test/`. The evaluator uses actual app decoding/downscaling, ROI input validation, eligibility and measurement flow, OOD rejection, thresholds, and the same shared decision function as the app. Failed/unavailable inputs stay in the denominator. It records expected labels, copy and known patient/source groups, ROI domain/provenance, model/policy identities, head and match scores, threshold-accepted labels, final reported labels, rejection reasons and stage/elapsed timings.

The current v3 policy ranks multiple accepted classes and reports the highest accepted one. It does **not** abstain on ambiguity. That behavior remains visible in `multiple_accepted` and `accepted_labels`; Phase 5 will introduce a separately versioned reporting policy. The report separates this deployed policy from head argmax and legacy MatchScorer argmax. Candidate-set FPR measures threshold acceptance before OOD rejection; displayed-class FPR measures final reports after all gates. Match percentiles are not disease probabilities.

Reports include image and equal-group weighting, explicit per-class support, accuracy, macro-F1, balanced accuracy, precision/recall/FPR, coverage, supported-condition coverage, selective accuracy, confusion matrices, and score-ranked risk/coverage curves. Baseline curves use their own score maxima. Whole groups are resampled 2,000 times with replacement, seed 42; the policy-versus-head difference uses paired draws. A repeated group draw receives another full unit of group weight. Undefined metrics or any unsupported bootstrap replicates produce null intervals with defined-replicate counts; missing support is never imputed as zero. Copy groups are not verified patients.

## Data dependencies and audit findings

All 30 training telogen-effluvium groups are listed in `data/manifests/reliability_label_review.csv`. `training_review/telogen_review.html` links all their local variants. Records include exact-file hash counts, decode/size checks, and boundary checks. Qualified duplicate-group, image-suitability and label-ambiguity decisions are **pending**, with reasons and reviewer fields left explicit. No label has been changed from predictions. The bounded error gallery is training-only, at most five groups per class/category, ordered by descending wrong-class margin, group ID, then image ID.

Two existing copy groups contain conflicting folder labels: training `g547` (six psoriasis images and one seborrheic-dermatitis image), and historical test `g30` (207 contact-dermatitis images and 30 seborrheic-dermatitis images). See `conflicting_copy_group_labels.csv`. These remain intact across folds and bootstrap draws; they require qualified review, not an automatic model-driven relabel.

External ingestion preserves explicit subject/case/source links, annotation provenance and native EXIF-corrected ROI coordinates. Source-specific mappings must be explicit members of the supported vocabulary; other labels remain OOD/unsupported. Exact hashing and the existing dihedral dHash/thumbnail/geometric near-copy checks include every primary split and additional supplied reference inventories. Connected identity/copy/parent-crop groups get one role before scoring; overlapping existing references are quarantined. Development and sealed confirmation receive separate manifests. Conflicting explicit roles fail. Output support lists connected groups separately from known subject/case IDs and does not certify independence or labels. The phase 3 evaluator rejects confirmation manifests before loading model resources.

Actual qualified independent external support is **zero**. Goals are 30 positive subjects/cases per class for development, 50 per class for confirmation, and 100 healthy plus 100 realistic non-scalp/unsupported cases in each role, including linked full images and manual ROIs. Candidate source entries come from existing local configuration and a prospective-collection placeholder; access, rights and label mapping still require source-specific verification. No new source or clinical label equivalence is assumed. TASK-014 qualified review and TASK-017 acquisition remain incomplete; broader promotion gates are blocked. Controlled local software experiments can continue, but Phase 4's qualified-review dependency must remain explicit.

## Validation and reproduction

Run commands and external metadata/reference-inventory details are in `HOW_TO_RUN.md`, under Phase 3 reliability evaluation. Every run directory is created exclusively. Frozen inputs are hash-checked before evaluation or gallery fitting. `--summarize` rebuilds reports from saved predictions into a new directory without another inference pass or model selection.

Verification includes nested fold coverage/disjointness, mixed-label connected groups, deterministic reduction and unsupported experiments, paired group resampling and undefined metrics, copy-weight invariance, candidate/displayed FPR separation, legacy OOD/multiple-match decisions, external exact/rotated-copy quarantine, identity/parent-linked roles, ROI/provenance validation, training-only gallery bounds, sealed-manifest rejection, and evaluator ROI/failed-input behavior, plus existing UI/CLI/offline integration regressions.

Active bundle, sidecar, model_v2 metrics, audited manifest, existing split and default configuration hashes match the preserved phase 1 snapshot. Phase 3 does not promote a model or change thresholds.


## Measured historical results

Exactly 2,111 historical images from 127 copy/connected groups were evaluated. The per-image head accuracy (0.553766) and legacy MatchScorer argmax accuracy (0.527238) reproduce preserved baseline scores. The shared deployed policy reported 2,059 matches, rejected 31 as no-match and 21 as OOD. There were 1,619 images with multiple threshold-accepted candidates before the final legacy decision.

| Weighting | Baseline | Macro-F1 | Coverage | Selective accuracy |
|---|---|---:|---:|---:|
| Image | Head argmax | 0.544327 | 1.000000 | 0.553766 |
| Image | Legacy match argmax | 0.549254 | 1.000000 | 0.527238 |
| Image | Deployed policy | 0.545273 | 0.975367 | 0.529383 |
| Equal group | Head argmax | 0.720334 | 1.000000 | 0.825678 |
| Equal group | Legacy match argmax | 0.731405 | 1.000000 | 0.830702 |
| Equal group | Deployed policy | 0.729217 | 0.989055 | 0.834892 |

The difference between image and group weighting reflects uneven variant counts and performance among groups. It is not a new model improvement or evidence of independent accuracy. There are no negative cases in this historical set, so any-condition false-report rates and their intervals are undefined. Cropped ROI and independent negative confirmation remain unmeasured.

The final report is `outputs/results/reliability/phase3/historical_report/metrics.json`, rebuilt from the same immutable raw JSONL using `--summarize`. Its definition records the raw prediction content digest and frozen protocol digest; no second inference pass is involved. Raw traces remain under `historical_test/`. Use the final report for baseline-specific score-ranked curves and candidate/displayed FPR distinctions.

The complete offline suite passed: `python -m pytest --run-model-integration --basetemp=.pytest-phase3-release-check` (235 tests). Ruff checks passed for the changed phase 3 code and tests.

The paired deployed-minus-head macro-F1 interval is undefined for both weighting modes: 1,969 of 2,000 replicates have full class support, and 31 omit support needed for the fixed-class macro metric. The report retains null endpoints rather than replacing unsupported classes with zero or dropping those draws. This is not evidence of a statistically supported model improvement.
