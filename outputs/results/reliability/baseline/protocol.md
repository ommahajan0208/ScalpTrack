---
goal: Fix upload and ROI correctness, reduce false condition reports, and improve independently evaluated classification
version: 1.0
date_created: 2026-12-20
last_updated: 2026-12-20
owner: ScalpTrack maintainers
status: Planned
tags: [bug, inference, evaluation, classification, calibration, data]
---

# Introduction

![Status: Planned](https://img.shields.io/badge/status-Planned-blue)

This plan addresses the four selected review findings: limited classification accuracy, excessive false matches, stale results after upload replacement, and classification that ignores the selected ROI. Implementation has not started. Tasks below are proposed work; research targets are not achieved results or clinical performance requirements.

Recommended sequence: preserve evidence; fix upload identity; fix ROI consistency; establish grouped evaluation; improve model candidates; tune the reporting policy; validate and release. Data acquisition can proceed alongside software work once the evaluation protocol is frozen.

## 1. Requirements & Constraints

### Verified local starting point

Inspection on 2026-12-20 found:

| Property | Current evidence |
|---|---|
| Saved model | Version 3.0; frozen MobileNetV2 plus logistic regression; healthy class disabled |
| Head test accuracy / macro-F1 | 0.553766 / 0.544327 |
| Match-score argmax test accuracy | 0.527238 |
| Telogen effluvium head recall | 0.208122 |
| Psoriasis / contact dermatitis validation FPR | 0.538549 / 0.530241; these measure class-threshold acceptance, not necessarily the single displayed label |
| Independent copy groups | Train 647; validation 146; historical test 127 |
| Runtime inspected | Python environment with scikit-learn 1.9.1, Streamlit 1.68.0, torch 2.6.0+cpu, torchvision 0.21.0+cpu |
| Previous verification | 187 tests passed, including optional model integration, using a project-local temporary directory |

Independent group support from `data/manifests/kaggle_hair_diseases_splits_v2.csv`:

| Condition | Train groups | Validation groups | Historical test groups |
|---|---:|---:|---:|
| Alopecia areata | 28 | 4 | 5 |
| Contact dermatitis | 109 | 15 | 7 |
| Folliculitis | 30 | 5 | 5 |
| Head lice | 43 | 13 | 15 |
| Lichen planus | 28 | 9 | 8 |
| Male pattern baldness | 42 | 7 | 8 |
| Psoriasis | 26 | 5 | 7 |
| Seborrheic dermatitis | 88 | 11 | 11 |
| Telogen effluvium | 30 | 9 | 7 |
| Tinea capitis | 224 | 68 | 55 |

- **REQ-001**: Results must be rendered only for the exact current image content, effective ROI, model artifact, preprocessing, and reporting policy.
- **REQ-002**: Classification, quality assessment, masks, and hair measurements must use the same validated ROI. Record the subsequent network preprocessing separately; an ImageNet center crop sees only part of that ROI.
- **REQ-003**: Missing ROI means the full decoded image. Invalid ROI must stop analysis and clear stale results; never silently fall back to the full image.
- **REQ-004**: Distinguish predictive accuracy from selective accuracy, which is accuracy among reported results. Report coverage whenever selective accuracy is reported.
- **REQ-005**: Preserve all current copy groups across evaluation boundaries. Use patient/session/source identity when available; copy groups must never be described as verified patients.
- **REQ-006**: Keep fitting, model selection, probability calibration, reporting-threshold selection, and final evaluation roles explicit. No final-evaluation sample may select a model or threshold.
- **REQ-007**: Historical test scores are already visible and have influenced planning. Retain that split as a historical regression benchmark; obtain a new sealed external or prospectively collected evaluation set for a new generalization claim. Reshuffling the known dataset does not create an untouched test set.
- **REQ-008**: Show condition-specific information only for a reported match. Abstention, OOD rejection, and unavailable results must not imply health or show a condition-specific recommendation.
- **REQ-009**: A 95% within-class recall objective does not establish precision, correct top-label accuracy, or OOD robustness. Current match percentiles are not probabilities of disease or a validated confidence scale.
- **REQ-010**: Change only the selected four issues and supporting contracts/evaluation. Stereo and unrelated performance work remain outside this plan.
- **CON-001**: Preserve the current offline inference contract. Reuse local MobileNetV2 weights initially. New weights require explicit setup provisioning, recorded licenses, and content hashes; never download during inference.
- **CON-002**: Follow `docs/external_data_policy.md`: external sources remain separate and validation-only until a source-specific benchmark is completed. Do not silently append them to training.
- **CON-003**: The Kaggle folder labels are not clinically adjudicated; some categories may not be reliably distinguishable from a photo. Record that limitation rather than forcing separation or relabeling based on model predictions.
- **CON-004**: The small independent validation counts prevent strong per-condition performance claims. Data targets below are planning minima, not a statistical power calculation.
- **PAT-001**: Persist experiment definitions and artifacts before examining evaluation results. Preserve the active bundle until a candidate passes release gates.

### Proposed research targets and release gates

| ID | Metric or behavior | Criterion |
|---|---|---|
| GATE-001 | Upload/ROI identity | All behavioral regressions in section 6 pass; no mismatched result renders |
| GATE-002 | Score provenance | UI, CLI, JSON, CSV, and PNG agree on effective ROI, model artifact, policy version, and verdict |
| GATE-003 | Model improvement | At least +0.03 absolute group-weighted macro-F1 against the matched baseline on training-only outer CV; paired group-bootstrap 95% interval for the difference has lower bound above zero |
| TARGET-001 | Image-level research benchmark | Aspirational historical-test macro-F1 >=0.60 and telogen effluvium recall >=0.40, evaluated once after the candidate is frozen; these are not optimization inputs or guaranteed outcomes |
| TARGET-002 | Reporting policy development | Maximize group-weighted recall subject to per-class precision >=0.80, FPR <=0.10, and at least 5 accepted independent groups on policy-development data; otherwise disable that class for reporting |
| GATE-004 | Independent policy confirmation | Before broader reporting, each enabled class needs at least 20 positive and 20 accepted independent groups in a sealed confirmation set, precision >=0.80, FPR <=0.10, and a group-bootstrap 95% precision lower bound >=0.65; report uncertainty and all failed classes |
| GATE-005 | Healthy and non-scalp false reports | On the new negative confirmation set, <=0.10 receive any condition report; provide an interval and breakdown by negative source |
| GATE-006 | Nontrivial coverage | Reported-result coverage on supported condition photos >=0.30 overall, with per-class coverage listed; failing this blocks promotion, not a relaxation of precision/FPR constraints |
| GATE-007 | Accuracy protection | Group-weighted macro-F1 must not regress by more than 0.02 for the candidate versus the matched baseline in independent confirmation; any lower-confidence conclusion is marked inconclusive |

The numerical targets are engineering proposals for this research app. If they cannot be met, retain a clearly marked research mode and abstain more often; do not lower them after viewing sealed results. A new development cycle requires a new confirmation set.

## 2. Implementation Steps

### Implementation Phase 1

- GOAL-001: Preserve the baseline and make upload identity correct. Priority P0. Estimated effort: 1 engineer-day. No dependency.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-001 | Add `scripts/evaluate_reliability.py` with an initial snapshot mode. Save baseline bundle/sidecar/metrics hashes, config hash, preprocessing version, split/group counts, package versions, and current scores to `outputs/results/reliability/baseline/`. Save the experiment protocol before new model selection. Do not overwrite model_v2 evidence. | No | Not scheduled |
| TASK-002 | Add pure helpers in `app/analysis_state.py`: `make_analysis_key(source_bytes, roi_xyxy, model_artifact_sha256, preprocessing_version, policy_id)` and `invalidate_analysis(state)`. Hash serialized length-delimited fields deterministically. Treat the filename only as display text. Include a model artifact digest because the existing model_id can be reused across rebuilds. | No | Not scheduled |
| TASK-003 | In `app/streamlit_app.py`, give the uploader a stable widget key and an `on_change` callback that clears analysis state. Apply the same invalidation to sample changes and ROI changes. Before every render compare the current analysis key with the stored key; clear state on decode failure, removal, or mismatch. Use `getvalue()` to avoid file-position dependence. | No | Not scheduled |
| TASK-004 | On analysis success, store result and analysis key together. On failure, delete result, key, and obsolete `analysis_name`. Recheck the current key before displaying or exporting the result. Keep user images in session memory; do not introduce cross-user image caches. | No | Not scheduled |
| TASK-005 | Add `tests/test_analysis_state.py` for same-name/different-content, same-content/different-name, upload removal, invalid replacement, changed sample, changed model artifact, changed policy, and failed analysis. Add a Streamlit render test using controlled source injection and state helpers; if uploader interaction is unsupported by the test harness, add a browser interaction test for replacement. | No | Not scheduled |

Completion: GATE-001 passes for upload identity. This patch can ship without retraining and must not change model scores for an unchanged image.

### Implementation Phase 2

- GOAL-002: Make ROI behavior consistent and traceable. Priority P0. Depends on TASK-002; other Phase 1 work may proceed independently. Estimated effort: 1-2 engineer-days.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-006 | In `app/engine.py::analyze`, classify `result['_arrays']['roi_rgb']` after `analyze_image` succeeds, rather than the original `rgb`. Preserve `roi=None` behavior. Check the cropped input has nonzero dimensions and minimum side 128 for deep classification; if smaller, return classification unavailable while retaining eligible measurement results. | No | Not scheduled |
| TASK-007 | Add classification input metadata: effective ROI coordinates, decoded-image shape, ROI shape/hash, preprocessing version, and input scope `full_image` or `roi`. Extend `src/scalptrack/schema.py`, JSON export, and result rendering consistently. Show the selected ROI and explain that the backbone applies its own resize/center crop. | No | Not scheduled |
| TASK-008 | In `scripts/run_pipeline.py`, validate the original EXIF-corrected ROI before coordinate mapping. Map minima with floor and maxima with ceil, clip only rounding drift, and reject an empty or out-of-bounds original ROI. Preserve and export original and normalized coordinates plus scale factors. For array/synthetic input derive dimensions from the array; do not attempt `load_image(None)`. | No | Not scheduled |
| TASK-009 | Add optional native decoded-pixel ROI coordinate controls inside an expander in `app/streamlit_app.py`; default to the full image and draw a preview rectangle. Reset controls when source content changes, validate through `io_utils.validate_roi`, and include the effective ROI in the analysis key. | No | Not scheduled |
| TASK-010 | In `tests/test_app_runtime.py`, use a recording backbone and a two-region fixture to prove the exact cropped pixels reach embedding. Verify crop/full-image equivalence when the ROI spans the full image and verify that only the ROI's pixels influence classification. In `tests/test_runtime_contract.py`, add app/CLI equality with EXIF rotation, downscaling, edge ROIs, invalid ROIs, and small crops. | No | Not scheduled |

Completion: GATE-001 and GATE-002 pass for ROI identity. Record cropped inputs as a distinct evaluation domain: correctness of cropping does not establish reliability of old thresholds on arbitrary crops. Until Phase 5 validates crop behavior, show ROI predictions only in explicitly marked research mode.

### Implementation Phase 3

- GOAL-003: Establish trustworthy evaluation and a targeted data program. Priority P1. Depends on Phase 2 for deployed-flow evaluation; the data inventory can start after TASK-001. Estimated software effort: 2-3 engineer-days; acquiring qualified images has a separate, unknown lead time.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-011 | Add `configs/reliability.yaml` declaring seeds `[17, 42, 73]`, outer CV folds 5, inner folds 3, candidate grids, weighting, metric definitions, data roles, and all targets above. Freeze the existing test membership and write a protocol digest. Fail before training if any fold lacks a class; reduce folds deterministically to the minimum available group count if >=3, otherwise mark that experiment unsupported. | No | Not scheduled |
| TASK-012 | Extend `scripts/evaluate_reliability.py` to persist per-image scores, accepted labels, final verdict, rejection reason, expected label, copy/patient/source group, ROI domain, and timings. Evaluate the actual shared decision policy, including OOD rejection, thresholding, and ambiguity handling. Keep head argmax and legacy MatchScorer metrics as separate baselines. | No | Not scheduled |
| TASK-013 | Add `src/scalptrack/reliability_metrics.py`: macro-F1, balanced accuracy, per-class precision/recall/FPR, any-condition false-report rate, coverage, selective accuracy, confusion matrices, and risk-versus-coverage curves. Compute both image-weighted and equal-group-weighted results. Resample whole groups with replacement for 2,000 paired bootstrap replicates; report undefined intervals rather than treating unsupported metrics as zero. | No | Not scheduled |
| TASK-014 | Produce a development error gallery from TRAIN-only outer-fold predictions: at most 5 independent groups per class per error category, chosen deterministically by largest wrong-class margin then group ID. Audit all 30 training telogen-effluvium groups for duplicate grouping, image suitability, and label ambiguity. Save decisions and reasons in `data/manifests/reliability_label_review.csv`; do not relabel from model predictions. Qualified label review is a data dependency, not a task an algorithm can certify. | No | Not scheduled |
| TASK-015 | Create `data/manifests/reliability_source_inventory.csv` recording candidate source, access status, rights, class mapping, subject/source identifiers, modality, negatives, and acquisition role. Prioritize under-supported classes, genuine healthy scalp photos, related unsupported conditions, and realistic non-scalp inputs. Do not assume generic dermatology labels map to the ten scalp labels. | No | Not scheduled |
| TASK-016 | Extend `scripts/ingest_external_dataset.py` to accept explicit subject/case/source metadata and preserve annotation provenance and ROI coordinates. Check exact/near duplicates against all existing splits; keep connected identity/copy groups together. Create separate external development and sealed confirmation manifests before evaluating the candidate. Unclear mappings remain OOD/unsupported. | No | Not scheduled |
| TASK-017 | Target at least 30 independent positive subjects/cases per class for added policy development, 50 per class for sealed confirmation, plus 100 healthy and 100 realistic non-scalp/unsupported cases in each external role. These are acquisition goals; report actual support and narrower scope when unavailable. Include full-image and manually annotated ROI cases, with subject-linked crops retained in the same role. Keep confirmation images out of error galleries and model selection. | No | Not scheduled |

Completion: reproducible fold manifests, complete deployed-policy baseline reports, and a source/support inventory exist. External acquisition being incomplete does not block controlled local experiments, but blocks independent promotion claims.

### Implementation Phase 4

- GOAL-004: Improve discriminatory performance with a bounded experiment sequence. Priority P1. Depends on TASK-011 through TASK-014. Estimated effort: 3-5 engineer-days plus measured CPU runtime; optional fine-tuning has a separate compute budget.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-018 | Add `scripts/train_reliability.py`. Tune on training-only grouped CV. Compare local frozen embeddings with logistic regression C `[0.003, 0.01, 0.03, 0.1, 0.3, 1.0]`, LinearSVC C `[0.01, 0.1, 1.0]`, and weighting modes `existing_image_class_balanced`, `equal_group`, and `equal_class_equal_group`. Define equal-group weight as inverse group size; define equal-class/equal-group weight as inverse `(images_in_group * groups_in_class)` and normalize weights to mean 1. Apply sample weights explicitly to supported scaler/estimator steps. | No | Not scheduled |
| TASK-019 | Use nested grouped evaluation: five outer training folds for evaluation and three inner folds for hyperparameters. All scalers, heads, calibrators, references, augmentation, and preprocessing selection must be fitted within the outer-training subset. Save fold IDs and predictions for all candidates and all three seeds. Select by mean group-weighted macro-F1; break ties by lower worst-class FPR, then lower warm latency, then lexicographic experiment ID. | No | Not scheduled |
| TASK-020 | After selecting the best head/weighting family, compare the existing `mobilenet_v2_center_crop_v1` against a versioned full-field letterbox-to-224 alternative using the same folds and local weights. Test labeled lesion visibility on manually reviewed development ROIs, full-image/ROI consistency, mild lighting shifts, blur, and border occlusion. Give every geometry a separate cache key and retrain/recalibrate it; do not reuse old embeddings or thresholds. | No | Not scheduled |
| TASK-021 | Build a calibrated-head candidate using sigmoid `CalibratedClassifierCV` with explicit precomputed group-disjoint folds. Inside each outer-training subset, fit a three-fold calibrated ensemble, where each calibrator sees only groups excluded from its associated estimator fit. Select hyperparameters only inside the training hierarchy. After selection, refit the same recipe on training groups and reserve the original validation set for policy development. Compare log loss, multiclass Brier score, and reliability diagrams; do not assume calibration improves top-1 accuracy. | No | Not scheduled |
| TASK-022 | Run a second, optional model experiment only if no frozen candidate passes GATE-003: fine-tune MobileNetV2 `features[17:19]` and a replacement classifier with earlier layers frozen; AdamW backbone lr 1e-5, head lr 1e-4, weight decay 1e-4, batch 16, max 20 epochs, patience 4 on inner development macro-F1. Keep pretrained BatchNorm running statistics frozen. Use train-only horizontal flips p=0.5, rotation +/-10 degrees, and brightness/contrast +/-0.1. Save seeds, early-stop epochs, and CPU/GPU timing. Use the same outer grouping; no synthetic image enters another fold. | No | Not scheduled |
| TASK-023 | Stop after the predeclared experiments. Retain the best non-inferior frozen baseline if GATE-003 fails; mark improvement inconclusive and prioritize independent labels/data. Do not switch to a larger network or add an ensemble solely to chase the already-observed historical test score. | No | Not scheduled |

Completion: a reproducible comparison identifies whether head weighting, geometry, calibration, or limited fine-tuning helps. A negative result is acceptable evidence; it is not permission to report an improvement.

### Implementation Phase 5

- GOAL-005: Replace the recall-only reporting rule with a validated policy that can abstain. Priority P1. Depends on Phase 3 evaluator and a frozen candidate from Phase 4. Estimated effort: 2-3 engineer-days.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-024 | Add `src/scalptrack/decision_policy.py` with pure `decide(scores, ood_result, eligibility, policy)`. Make `engine.classify`, training evaluation, CLI, and export use the same function. Keep score production separate from decisions. Provide verdicts `match`, `ambiguous`, `no_match`, `ood`, and `unavailable`. Only `match` has a public `predicted_label`; retain nearest/ranked labels under explicitly research-only fields. Preserve a compatibility adapter for legacy bundles. | No | Not scheduled |
| TASK-025 | Evaluate two preregistered score families: legacy MatchScorer and the calibrated head candidate. For legacy scoring, construct class-reference distributions using TRAIN-only reference groups disjoint from the head-fitting groups, and choose weights only in grouped training CV. Never fit the reference CDF on the same validation records used to tune/report threshold performance. The current self-referenced percentile scores remain a historical comparator. | No | Not scheduled |
| TASK-026 | On policy-development records, enumerate each class's unique observed score thresholds plus an explicit disabled sentinel. Use equal-group sample weights, count unique accepted groups, and select the threshold with highest recall satisfying TARGET-002; ties choose higher precision then higher threshold. Persist complete precision/recall/FPR/support curves and disabled reasons. Select between score families on development data only using eligible-class macro recall, then selective accuracy, then simpler calibrated-head implementation. Do not directly apply the binary `TunedThresholdClassifierCV` as a ten-class solution. | No | Not scheduled |
| TASK-027 | Apply decision order: input/ROI eligibility, OOD rejection, per-class thresholds, then ambiguity. Zero accepted labels => no_match; exactly one => match; more than one => ambiguous. Show an unranked research candidate set for ambiguous cases, without condition-specific guidance. Evaluate both candidate-set FPR and final displayed-label FPR, because they have different meanings. Retain healthy reporting disabled. | No | Not scheduled |
| TASK-028 | Retune the OOD similarity cutoff on development groups and realistic negative sources using thresholds from observed similarities. Maximize supported-condition retention subject to any-condition negative false-report rate <=0.10; if infeasible, mark the candidate unsupported. Validate ROI/full-image domains separately; unsupported crop domains return unavailable. Do not describe eleven generic images as proof of scalp recognition. | No | Not scheduled |
| TASK-029 | Update `app/streamlit_app.py`, `src/scalptrack/viz.py`, and exports to respect all verdicts. Remove fixed `top>=0.75` strong-match language and global minimum-threshold claims. Show score semantics accurately; even calibrated model probabilities are not clinical disease probabilities. For no_match/ambiguous/OOD show no condition-specific care and no healthy implication. | No | Not scheduled |

Completion: deterministic policy tests pass, and every reported condition has an auditable threshold, sample support, and decision trace. High recall is no longer the sole acceptance criterion. Increased abstention is measured explicitly rather than hidden as an accuracy gain.

### Implementation Phase 6

- GOAL-006: Validate the complete flow and publish only supported improvements. Priority P1. Depends on Phases 1-5 and access to confirmation data for broader promotion. Estimated effort: 1-2 engineer-days after data availability.

| Task | Description | Completed | Date |
|------|-------------|-----------|------|
| TASK-030 | Freeze candidate artifact, preprocessing, enabled classes, thresholds, OOD policy, and data-role digests. Run the historical regression set once. Run sealed confirmation once, with separate full-image, ROI, healthy, unsupported-condition, and non-scalp reports. Apply GATE-003 through GATE-007 as written, and list all failed or unmeasurable conditions. A failed confirmation returns to development and requires new confirmation data. | No | Not scheduled |
| TASK-031 | Write a version 4.0 bundle contract containing `score_type`, calibrated estimator/reference recipe, per-class enabled flags and thresholds, policy version, model content identity, grouping provenance, ROI-domain support, inference-only config fingerprint, training protocol digest, and calibration/decision manifest digests. Extend `deep.validate_bundle` with explicit 3.0 legacy and 4.0 branches; never rewrite old metadata to imitate a new model. | No | Not scheduled |
| TASK-032 | Save candidate bundle, sidecar, and report under a new run directory. Load and validate the saved candidate, then switch a single active-model pointer atomically after required gates pass. Keep the previous pointer/artifacts available for rollback. Key Streamlit resource loading by active artifact identity so promotion invalidates both resources and per-session analyses. | No | Not scheduled |
| TASK-033 | Add synthetic policy/identity/ROI tests to default CI. Add a separate artifact-provisioned offline integration job for real model, UI/CLI/export equivalence, and verdict rendering. Run the default suite and `python -m pytest --run-model-integration`; use a new project-local `--basetemp` if the machine's system temp directory is inaccessible. | No | Not scheduled |
| TASK-034 | Update README and HOW_TO_RUN with active-model selection, score meanings, group support, historical versus independent results, enabled/disabled classes, and coverage. Write `reports/reliability_plan_results.md` linking run artifacts. Report only measured wins, failed targets, and unresolved data needs. | No | Not scheduled |

Completion: all relevant correctness and promotion gates pass, or the candidate remains in research mode with explicit failed gates. Do not replace the active model merely because training completed.

## 3. Alternatives

- **ALT-001**: Raising every threshold to a fixed 0.5 is rejected. Class score distributions differ, and current percentile scores are not probabilities.
- **ALT-002**: Keeping 95% recall and showing the highest passing condition is rejected as the primary policy. High set recall can coexist with poor precision and multiple plausible classes.
- **ALT-003**: Training a much larger network first is deferred. The effective sample count is small; establish grouped data quality and frozen-feature baselines first. Limited transfer-learning experiments follow a bounded protocol [R7].
- **ALT-004**: Treating the current `MatchScorer` as certified conformal inference is rejected. Reference reuse, data dependence, grouping, adaptation, and optional healthy scaling require additional analysis. Formal conformal sets are a separate research extension; their coverage objective also does not bound false reports or guarantee singleton accuracy [R8].
- **ALT-005**: Adding a healthy class from a handful of related images is rejected. Use independently sourced healthy negatives for rejection evaluation first; a healthy classifier requires its own subject-held-out protocol.
- **ALT-006**: Automatically cropping from heuristic hair/face masks is deferred. Use explicit ROIs to establish correct input scope before evaluating automatic localization.
- **ALT-007**: Source-held-out evaluation is preferred when identifiers are available, but missing sources/patients must remain marked unknown. Do not infer demographics or subject identities automatically from image appearance.

## 4. Dependencies

- **DEP-001**: Existing local weights, audited manifest, v2 copy-group split, trained bundle, and metrics remain accessible and unmodified during baseline preservation.
- **DEP-002**: Existing NumPy, pandas, scikit-learn, torch, torchvision, Pillow, pytest, and Streamlit are sufficient for initial phases. Research used versioned scikit-learn 1.9 documentation and torchvision 0.21 documentation matching the inspected runtime. Verify APIs against the declared supported package range before implementation.
- **DEP-003**: Qualified label review and source/subject metadata are needed for defensible ambiguous-class decisions. Model agreement is not label adjudication.
- **DEP-004**: Rights-cleared independent positive and negative evaluation data are required for confirmation gates. This is a data dependency, not something additional compute can substitute for.
- **DEP-005**: Optional fine-tuning requires a measured compute budget. Retain the CPU-compatible frozen path if the experiment cannot finish under available resources.
- **DEP-006**: Phase order is `1 -> 2 -> 3 -> 4 -> 5 -> 6`; TASK-015 through TASK-017 may overlap software phases after the protocol is frozen. No multi-agent delegation is required by this plan.

## 5. Files

| ID | Path | Planned role |
|---|---|---|
| FILE-001 | `app/analysis_state.py` | New content/ROI/model/policy analysis identity helpers |
| FILE-002 | `app/streamlit_app.py` | Invalidation, ROI controls, verdict-aware presentation |
| FILE-003 | `app/engine.py` | Classify effective ROI; score/policy separation; artifact identity |
| FILE-004 | `src/scalptrack/decision_policy.py` | New shared decision policy |
| FILE-005 | `src/scalptrack/reliability_metrics.py` | New grouped/selective metrics and intervals |
| FILE-006 | `src/scalptrack/deep.py` | Versioned preprocessing and model contracts |
| FILE-007 | `src/scalptrack/schema.py`, `src/scalptrack/viz.py`, `src/scalptrack/exports.py` | Traceable input scope and consistent public verdicts |
| FILE-008 | `scripts/run_pipeline.py` | Validated ROI coordinate mapping and shared policy |
| FILE-009 | `scripts/train_reliability.py`, `scripts/evaluate_reliability.py` | New bounded experiments and evaluator |
| FILE-010 | `scripts/train_deep.py`, `scripts/rebuild_deep_bundle.py` | Integrate shared policy and artifact writing; retain legacy reproducibility |
| FILE-011 | `scripts/embed_dataset.py`, `src/scalptrack/cache_utils.py` | Distinct cache identities for preprocessing and ROI changes |
| FILE-012 | `scripts/ingest_external_dataset.py`, `configs/reliability.yaml` | Explicit data roles, identity metadata, and frozen experiment protocol |
| FILE-013 | `tests/test_analysis_state.py`, `tests/test_decision_policy.py`, `tests/test_reliability_metrics.py` | New targeted regressions |
| FILE-014 | `tests/test_app_runtime.py`, `tests/test_runtime_contract.py`, `tests/test_pipeline.py` | ROI and end-to-end behavior |
| FILE-015 | `.github/workflows/tests.yml`, `README.md`, `HOW_TO_RUN.md` | Verification and measured-result documentation |
| FILE-016 | `data/manifests/reliability_*.csv`, `outputs/results/reliability/`, `models/kaggle_hair_diseases/reliability/`, `reports/reliability_plan_results.md` | Auditable data roles and isolated artifacts; confirm ignore rules before committing any images or identifying metadata |

## 6. Testing

- **TEST-001**: Same filename with different image bytes invalidates all prior results before rendering; changed filename with identical content never associates results with different pixels.
- **TEST-002**: Removing input, switching samples, decoding invalid replacement bytes, and an analysis failure remove stale result and export state.
- **TEST-003**: Changing only model bytes, preprocessing, policy, or ROI changes the analysis key; unrelated UI reruns preserve a valid analysis.
- **TEST-004**: A recording backbone receives exactly the validated ROI array. A full-frame ROI and absent ROI produce equivalent classification; different pixels outside the ROI cannot change the ROI embedding.
- **TEST-005**: EXIF rotation, portrait/landscape downscaling, boundary rounding, invalid ROI, very small ROI, and synthetic array ROI all follow the documented coordinate contract.
- **TEST-006**: Group sets are disjoint for every fit/calibration/selection/evaluation boundary; folds cover the intended IDs exactly once; a leaked or unsupported fold fails early.
- **TEST-007**: Duplicating variants within a group does not change total group weight. Bootstrap resamples whole groups and produces reproducible outputs for a fixed seed.
- **TEST-008**: Threshold selection is deterministic, returns disabled for infeasible constraints, and distinguishes candidate-set acceptance from the actual displayed condition. A development label change cannot affect a frozen model fit or sealed membership.
- **TEST-009**: OOD overrides otherwise high class scores; zero/one/multiple accepted classes return no_match/match/ambiguous; no rejected verdict exposes a public condition label or condition-specific guidance.
- **TEST-010**: UI, CLI, JSON, CSV, and PNG match on verdict, input ROI, model identity, and policy. Ranking fields cannot accidentally become the public prediction.
- **TEST-011**: Saved candidate round-trips offline; old version 3 bundles remain explicitly legacy-compatible; invalid version 4 metadata fails closed; rollback restores both resources and session identity.
- **TEST-012**: Statistical evaluation uses real held-out groups and reports coverage and uncertainty. Unit tests validate algorithms and invariants; they cannot establish improved real-image accuracy.

## 7. Risks & Assumptions

- **RISK-001**: Four or five validation groups per class give unstable thresholds. More image augmentations do not solve independent support; acquisition and conservative class disabling may be required.
- **RISK-002**: Precision changes with deployment prevalence. Report source/class mix and avoid transferring a dataset precision claim to arbitrary uploads.
- **RISK-003**: Correct ROI cropping changes the input distribution. Re-evaluate OOD and reporting thresholds on representative crops; keep unsupported ROI domains explicit.
- **RISK-004**: Calibrating probabilities can improve score interpretation without improving discriminative accuracy. Measure both separately [R3].
- **RISK-005**: Abstention can make accepted accuracy look strong while answering almost nothing. Always include coverage, per-class coverage, and rejection reasons [R5].
- **RISK-006**: Label ambiguity and source shortcuts may cap performance. Auditing and source-held-out evaluation take precedence over endlessly increasing model capacity [R6].
- **RISK-007**: The present test split is already exposed. A new split of known photos cannot justify an untouched-test claim.
- **RISK-008**: Independent confirmation gates may be infeasible with available data. The correct outcome is a narrower research result or disabled classes, with the failed gates recorded.
- **ASSUMPTION-001**: This work targets an educational research application and makes no clinical diagnostic-performance claim.
- **ASSUMPTION-002**: Software estimates assume one engineer familiar with the repository. Total is approximately 10-16 engineer-days, excluding external review/acquisition and optional model-training runtime. These are planning estimates, not completion guarantees.
- **ASSUMPTION-003**: The user requested a plan; no training, model replacement, external acquisition, or application implementation is authorized by creation of this document alone.

## 8. Related Specifications / Further Reading

Research consulted on 2026-12-20. Local implementation prescriptions and numeric gates above are project decisions; the sources support the underlying methods rather than those exact targets.

- **R1**: [Streamlit file uploader API](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader) and [Session State callbacks](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.session_state): invalidate application state on input changes and read upload bytes without filename-based identity.
- **R2**: [scikit-learn 1.9 decision-threshold tuning](https://scikit-learn.org/1.9/modules/classification_threshold.html): distinguish score estimation from decision rules and tune on data separate from estimator fitting; the helper described is a binary-classification tool.
- **R3**: [scikit-learn 1.9 probability calibration](https://scikit-learn.org/1.9/modules/calibration.html): classifier fitting and calibration need disjoint data; sigmoid is a reasonable small-sample candidate, while flexible calibration risks overfitting. Group-disjoint folds must be supplied explicitly here.
- **R4**: [scikit-learn 1.9 StratifiedGroupKFold](https://scikit-learn.org/1.9/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html): preserve non-overlapping groups while attempting class balance. This cannot recover unknown patient identities.
- **R5**: [Geifman and El-Yaniv, Selective Classification for Deep Neural Networks, NeurIPS 2017](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html): motivates evaluating error versus the fraction of inputs accepted. No guarantee from that paper is automatically inherited by this app.
- **R6**: [Investigating the Quality of DermaMNIST and Fitzpatrick17k Dermatological Image Datasets, Scientific Data 2025](https://www.nature.com/articles/s41597-025-04382-5): relevant evidence for dermatology duplicate/partition audits; it does not validate the Kaggle scalp labels or provide a ready ten-class replacement.
- **R7**: [PyTorch transfer-learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) and [torchvision 0.21 MobileNetV2](https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.mobilenet_v2.html): distinguish frozen feature extraction from fine-tuning and document weight-specific preprocessing. No framework upgrade is implied by reading a newer tutorial.
- **R8**: [Angelopoulos and Bates, A Gentle Introduction to Conformal Prediction](https://arxiv.org/abs/2107.07511): formal prediction sets need a defined calibration construction and assumptions; set coverage is not a class-precision or OOD guarantee.
- **R9**: Local contracts: [external data policy](../docs/external_data_policy.md), [current model metadata](../models/kaggle_hair_diseases/deep_bundle.json), [current metrics](../outputs/results/model_v2/metrics.json), and [strict split](../data/manifests/kaggle_hair_diseases_splits_v2.csv).
