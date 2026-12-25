# Development workflows

Complete the [one-time setup](../HOW_TO_RUN.md#one-time-setup) first. Run commands from the repository root with the project environment active (PowerShell: `.\.venv\Scripts\Activate.ps1`).

## 3. Use the local dataset

Your supplied `archive.zip` is already extracted and mapped under
`data/raw/kaggle_hair_diseases/Hair Diseases - Final/`.
For another local checkout, import an existing archive:

```bash
python scripts/download_dataset.py --archive archive.zip --version 1
```

The historical script name is retained, but it only imports local files. It never
calls Kaggle, reads API credentials or fetches data. Existing files are preserved.
For an already extracted dataset, use `--record-only --version 1`.

The [original dataset reference](https://www.kaggle.com/datasets/sundarannamalai/hair-diseases)
is retained for attribution. See [local dataset setup](dataset_setup.md) for details.

## 4. Run the pipeline

Use sections 4.1 and 4.2b to rebuild the deep application model. Section 4.2 trains the separate classical baseline; sections 4.3 through 4.6 cover notebooks, inference and reports.

### 4.1 Audit the dataset (about 2 minutes)

```bash
python scripts/audit_dataset.py
```

This decodes every image, finds duplicates and augmented copies, excludes copies that carry
conflicting labels, and writes a duplicate-grouped train/validation/test split to
`data/manifests/kaggle_hair_diseases_manifest.csv`.

### 4.2 Train and evaluate the classifier (about 15–25 minutes the first time)

```bash
python scripts/train_classifier.py
```

For a quick trial run, cap the images per class and split:

```bash
python scripts/train_classifier.py --max-per-class 200
```

Outputs:
- the model in `models/kaggle_hair_diseases/baseline_bundle.joblib` (plus `.json` metadata);
- metrics in `outputs/results/classification/kaggle_hair_diseases/metrics.json`;
- confusion matrices in `outputs/figures/05_classification/`.

Features are cached in `data/derived/`, so re-running is fast.

### 4.2b Prepare offline weights and train the application model

The application requires a version 3 bundle. Version 2 bundles must be retrained;
changing their metadata does not supply validation thresholds or compatible provenance.
Healthy predictions stay disabled in the application rebuild until person-held-out
healthy validation is available.

The pretrained weights are already present locally. Verify them with:

```bash
python scripts/prepare_weights.py
```

To import weights from another local location, use
`python scripts/prepare_weights.py --from-file path/to/weights.pth`. Missing assets
produce a clear error; inference never fetches them automatically. The
[official weight link](https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth)
is preserved; explicit setup provisioning is available with
`python scripts/prepare_weights.py --download`. Other reference and font links are preserved.

With the development environment active, build the embeddings and train the model:

```bash
python scripts/embed_dataset.py
```

```bash
python scripts/train_deep.py
```

`embed_dataset.py` extracts frozen MobileNetV2 features for all images (about 5 minutes, cached in
`data/derived/`). `train_deep.py` builds the historical v2 copy-grouped split, trains and selects the model on
validation, evaluates the test set once, and saves `models/kaggle_hair_diseases/deep_bundle.joblib`
plus `outputs/results/model_v2/metrics.json`.

If the audited manifest and `*_splits_v2.csv` are already available, rebuild the
application bundle without rerunning the classical research comparison:

```bash
python scripts/rebuild_deep_bundle.py
```

This verifies every source image against the audited content hash, checks split
coverage and group separation, selects the head on validation, calibrates all ten
condition thresholds, evaluates the held-out test split, and saves a version 3
bundle plus a readable JSON sidecar. Embeddings checkpoint every 256 images.
The previous bundle is preserved as `deep_bundle.previous.joblib` on first replacement.

Verify the actual local weights and trained bundle with network access disabled
inside the integration test:

```bash
python -m pytest --run-model-integration
```

### 4.3 Run all notebooks (about 5–10 minutes)

```bash
python scripts/run_notebooks.py
```

```bash
python scripts/check_notebooks.py
```

The second command lists each notebook with its executed-cell count and errors (it should report 0 errors).
To work interactively instead, run `jupyter lab notebooks` and open the notebooks **in order, 00 → 08**,
using *Run All*.

### 4.4 Analyse a single image

```bash
python scripts/run_pipeline.py --image "data\raw\kaggle_hair_diseases\Hair Diseases - Final\test\Psoriasis\psoriasis_0026.jpg"
```

To analyse only part of the image, add `--roi X0 Y0 X1 Y1` (pixel coordinates in the original image).
The result panel, JSON and CSV are written to `outputs/results/pipeline/`.

### 4.5 Web app

```bash
python -m streamlit run app/streamlit_app.py
```

Open <http://localhost:8501>, then upload a scalp photo or choose a sample image. It needs the version 3 bundle from step 4.2b.

### 4.6 Summary report

```bash
python scripts/generate_report.py --run-tests
```

This writes `reports/capability_status.md`, which lists which capabilities are verified, exploratory,
synthetic-only or unavailable, based on the files on disk.

## 5. Where to find the results

| What | Where |
|---|---|
| Dataset audit (counts, duplicates, splits) | `data/manifests/kaggle_hair_diseases_audit_report.json`, notebook 00 |
| Classifier metrics | `outputs/results/classification/kaggle_hair_diseases/metrics.json`, notebook 05 |
| All figures, per notebook | `outputs/figures/<notebook>/real/` and `.../synthetic/` |
| Integrated demo output | `outputs/demo/real/` and notebook 08 |
| Capability summary | `reports/capability_status.md` |

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| `Dataset 'kaggle_hair_diseases' was not found` (exit code 2) | Check the folder layout in step 3 |
| `No manifest at ...` | Run step 4.1 before 4.2 |
| `No trained model bundle` in notebook 08 | Run step 4.2 (notebook 08 then falls back to the synthetic demo model) |
| `This OpenCV build has no CascadeClassifier` | `pip install "opencv-python-headless<5"` |
| A notebook seems to hang on the widget cell | Widgets need interactive Jupyter. `run_notebooks.py` skips them automatically |
| `ModuleNotFoundError: scalptrack` | Activate the environment and run `pip install -e .` |

## 7. For developers

| Task | Command |
|---|---|
| Lint and format | `ruff check src scripts tests` and `ruff format src scripts tests` |
| Edit a notebook | Change its source in `scripts/nbbuild/nbXX.py`, run `python scripts/build_notebooks.py XX`, then `python scripts/run_notebooks.py XX` |
| Change a parameter | Edit `configs/default.yaml`. No code changes are needed |

Before reliability experiments, preserve the current saved evidence:

```bash
python scripts/evaluate_reliability.py --snapshot
```

This records artifact hashes, configuration, package versions, split/group counts,
saved scores, and a copy of the experiment plan under
`outputs/results/reliability/baseline/`. It does not run inference or train a model.
An existing destination is never overwritten; use `--out` with a new directory
for another snapshot. The baseline identifies the original model by its content
hash; retain that model artifact separately before replacing it in later phases.

Web app results belong to the uploaded bytes, effective image region, model
artifact, preprocessing, and policy. Replacing or removing an upload clears its
analysis, even when the replacement has the same filename. Model replacement
also invalidates cached resources and previous session results.

Use the optional region-of-interest expander to enter coordinates in the original,
EXIF-corrected image. Coordinates are `(x0, y0, x1, y1)`, with exclusive maxima;
the default is the full image. The yellow rectangle shows the effective region
after normalization to a maximum side of 1024 pixels. CLI `--roi` uses the same
native coordinates, mapped with floor minima and ceil maxima. Invalid regions
stop analysis. Crops below 128 pixels on either normalized side disable deep
classification while retaining eligible measurements.

Classification, quality, masks, and hair measurements use that same region.
MobileNetV2 subsequently resizes its short side to 256 pixels and center crops
224 pixels, so it sees only part of the region. Cropped predictions are explicitly
in research mode: existing thresholds have not been validated for arbitrary crops.
JSON and CSV include the original/normalized coordinates, scale factors, ROI
shape and pixel hash, preprocessing, model artifact, policy, and verdict. PNG
panels show the region and input scope and embed classification provenance in
their `Description` metadata.

The application labels classification, quality, segmentation, hair measurement,
stereo/depth, and ROI detection as separate capabilities. Segmentation,
measurements, and depth are research outputs; they are not clinical measurements
or evidence that the classifier is medically validated.


### Phase 3 reliability evaluation

Freeze the protocol before fitting or examining new results. Every destination must be new:

```powershell
python scripts/evaluate_reliability.py --freeze-protocol --out outputs/results/reliability/my_run/protocol
python scripts/evaluate_reliability.py --training-gallery --frozen outputs/results/reliability/my_run/protocol --out outputs/results/reliability/my_run/training_review
python scripts/evaluate_reliability.py --evaluate --role test --frozen outputs/results/reliability/my_run/protocol --out outputs/results/reliability/my_run/historical_test
```

`configs/reliability.yaml` fixes seeds, grids, group weighting, roles, bootstrap settings, and targets. `protocol.json` identifies the exact configuration, existing memberships, and all outer/inner folds by content hashes. Every class must occur in every fitting and evaluation fold. Folds reduce deterministically to available support, with a minimum of three. Mixed-label copy groups stay together; conflicting labels require qualified review. Existing test membership stays frozen and already exposed.

The gallery fits a **predeclared fixed head** inside training-only outer folds, using local frozen embeddings. It performs no phase 4 candidate selection and uses no validation-fitted MatchScorer references or thresholds. `gallery.html` contains at most five independent groups per class/category; `telogen_review.html` includes every training telogen-effluvium group. Both refer to local images without copying them. Copy groups are not verified patients. Complete the review CSV with a qualified reviewer, decisions, and reasons; predictions cannot adjudicate labels.

The deployed evaluator uses the app's upload decode, ROI validation, measurement pipeline, eligibility checks, and shared legacy policy. It records per-image class/head scores, accepted sets, final reported labels, rejection reasons, ROI/model/policy provenance, and timings in JSONL and CSV. Reports separate head argmax, legacy MatchScorer argmax, and deployed reporting, with image and equal-group weighting, whole-group 2,000-replicate intervals, coverage, selective accuracy, confusion matrices, and score-ranked risk/coverage curves. Undefined support produces null intervals. The original Phase 3 snapshot selected the highest accepted score on multiple acceptance. The current app abstains on ambiguity. Running this baseline does not change the active bundle.

To rebuild reports from saved predictions without another inference pass:

```powershell
python scripts/evaluate_reliability.py --summarize --predictions outputs/results/reliability/my_run/historical_test/predictions.jsonl --frozen outputs/results/reliability/my_run/protocol --out outputs/results/reliability/my_run/report
```

For external ingestion, `--output` is now a **new directory** containing separate `external_development.csv`, `sealed_confirmation.csv`, and (when applicable) quarantined-overlap manifests. Use a private location for identifiers. Do not commit private images, annotations, or identifiers. The public source/support inventories only describe acquisition status and goals.

```powershell
python scripts/ingest_external_dataset.py --root data/raw/new_source --source new_source --url https://example.org/source --license "record verified terms" --version 1 --label-map mapping.json --metadata private_metadata.csv --output data/manifests/external_new_source
```

Metadata is a CSV keyed by `relative_path`, with optional `patient_id`, `case_id`, `source_group` (case/contributor/page identity, never a class folder), `parent_image_id`, `annotation_provenance`, `bbox_xyxy` (JSON native EXIF-corrected coordinates), `requested_role`, `modality`, and `negative_kind`. ROI annotations require provenance. Linked parent/crop images and connected identity/copy groups stay in one role. Unmapped labels remain OOD/unsupported. Exact and transformation-aware near-copy checks include **all primary splits**. For each previously ingested external inventory, also supply `--reference-manifest path.csv --reference-root data/raw/source` (repeat for every role/source). Overlap with any existing reference is quarantined. Group role assignments occur before scoring, are deterministic, and reject conflicting explicit roles.

Only external development can be evaluated during phase 3:

```powershell
python scripts/evaluate_reliability.py --evaluate --external-manifest data/manifests/external_new_source/external_development.csv --image-root data/raw/new_source --frozen outputs/results/reliability/my_run/protocol --out outputs/results/reliability/my_run/external_development
```

Confirmation manifests are rejected by this evaluator. Keep them sealed until candidate freeze and phase 6. Rights-cleared independent acquisition and qualified label review remain data dependencies. See `data/manifests/reliability_acquisition_support.csv` for actual qualified support, and `reports/reliability_phase3.md` for the implementation record.

### Phase 4 bounded training experiments

Use the project environment (`.venv/Scripts/python.exe` on this Windows checkout).
Prepare a run definition without embeddings or estimator fitting:

```powershell
python scripts/train_reliability.py --frozen outputs/results/reliability/phase3/protocol --destination outputs/results/reliability/phase4/preparation --prepare-only
```

This writes a sibling `_intent.json` with protocol, code, package and local-weight
identities, TRAIN support and an estimator-fit count estimate. Complete Phase 3's
qualified label review before interpreting real-data model comparisons. The full
experiment uses a **different new destination**:

```powershell
python scripts/train_reliability.py --frozen outputs/results/reliability/phase3/protocol --destination outputs/results/reliability/phase4/run1
```

The fixed 27-recipe grid uses training-only nested grouped CV for all three seeds.
Each outer training subset selects a head/weighting family inside its inner folds,
then compares center crop and full-field letterbox, retuning C within that family.
Both geometries have independently computed content-checked caches. Only frozen
TRAIN images are opened, including during cache hashing. Each calibrated ensemble
uses explicit group-disjoint three-fold sigmoid fitting; the original validation
set remains reserved for reporting-policy development. No weights are downloaded.

The new directory contains the experiment definition, copied protocol/folds,
all inner and outer predictions, selection scores, calibration memberships,
group-weighted log loss/Brier/reliability diagrams, paired group-bootstrap gate
results and an offline round-tripped `candidate.joblib`. This artifact has type
`research_calibrated_head.v1`; it is **not an app bundle**. Its estimator consumes
L2-normalized embeddings with a final group-code column (ignored during
prediction). It has no reporting policy or OOD/ROI validation. Head argmax fields
in the research records are not public condition reports. Model probabilities
are not clinical disease probabilities.

Optional `--reviewed-rois path.csv` enables held-outer-group geometry and stress
probes. The CSV requires unique frozen TRAIN `image_id`, JSON `roi_xyxy` and
`lesion_xyxy` rectangles in native EXIF-corrected coordinates,
`review_status=qualified_reviewed`, `reviewer`, and `annotation_provenance`.
The lesion rectangle must lie within the ROI. Probes compare full image/ROI,
brightness +/-10%, blur and 5% border occlusion. Rectangle retention measures
geometry only; it does not certify clinical lesion visibility. Missing reviewed
annotations remain an explicit pending result.

Failed or inconclusive GATE-003 results retain the active frozen baseline. The
runner conservatively requires a mean macro-F1 gain of at least 0.03 and a
positive paired interval in every seed. Optional fine-tuning is deferred until
the frozen experiment is evaluated and a separate compute budget is recorded.
Neither training nor passing this training-only gate promotes the model. See
`reports/reliability_phase4.md` for implementation and execution status.
# Phase 5 reporting policy development

Inference now uses singleton abstention: only one enabled class passing its
threshold can be reported. Multiple passing classes return `ambiguous`; rejected
inputs expose no public condition label or condition-specific guidance. Healthy
reporting is disabled. The current v3 scores and numeric thresholds remain an
explicit research comparator. Unsupported crop domains return classification
unavailable while eligible measurements remain available.

Prepare a new development run without fitting or reading development images:

```powershell
.venv/Scripts/python.exe scripts/develop_reporting_policy.py --frozen outputs/results/reliability/phase3/protocol --destination outputs/results/reliability/phase5/my_preparation --prepare-only
```

After completing the Phase 4 frozen-candidate run and obtaining rights-cleared
development data, run the preregistered two-family comparison:

```powershell
.venv/Scripts/python.exe scripts/develop_reporting_policy.py --frozen outputs/results/reliability/phase3/protocol --candidate outputs/results/reliability/phase4/run1/candidate.joblib --destination outputs/results/reliability/phase5/external_development_run1 --external-manifest data/manifests/external_example/development.csv --image-root data/external/example
```

Use manifests from the external-ingestion workflow. Records require `image_id`,
`group_id`, `relative_path`, `mapped_label`, `acquisition_role=external_development`,
`roi_domain`, `source` and `negative_kind` (`healthy`, `non_scalp`, or
`unsupported_condition` for negative images). Native ROI records additionally need
`bbox_xyxy`, `review_status=qualified_reviewed`, a named `reviewer`, and annotation provenance.
The ingestion domain name `manually_annotated_roi` is accepted and normalized to `roi`.
Connected subject/copy groups must be disjoint from the frozen corpus. A domain
without positive, healthy and realistic non-scalp support remains unavailable.
Validation alone cannot establish that support. Test and sealed confirmation data
cannot select thresholds or score families.

Keep identifying external artifacts under a destination whose directory name
starts with `external`, as above, so the existing ignore rule covers them.
Every destination is exclusive; choose a new directory for another run.
The output contains complete threshold/OOD curves, support, disabled reasons,
scores, decisions, coverage, source breakdowns and fitted reference allocations.
Neither preparation nor development replaces the active model. Independent
confirmation still needs new data; Phase 6 provides the v4 release tooling. See
[the Phase 5 report](../reports/reliability_phase5.md) for limitations and verification.

# Phase 6 validation and release

The active artifact stays at `models/<primary>/deep_bundle.joblib` until an
explicit release succeeds. An optional `models/<primary>/active_model.json`
selects a relative artifact path and its SHA-256. Invalid pointers fail closed.
Both app and default CLI resolve the pointer. Streamlit checks artifact content
on every rerun; promotion and rollback invalidate cached resources and stale
session results. Inference never downloads weights.

Record missing prerequisites without opening historical or confirmation images:

```powershell
.venv/Scripts/python.exe scripts/release_reliability.py prepare --destination outputs/results/reliability/phase6/my_preparation
```

Once qualified review and Phase 4/5 development are complete, prepare a local
role directory containing `fit.csv`, `calibration.csv`, `decision.csv`,
`historical.csv`, and `confirmation.csv`. All records require `image_id`,
`group_id`, `source_sha256` (the original image bytes). Group identities must
already connect copies, subject/session identifiers and related crops through
the ingestion audit. Unknown patient identity remains unknown.

The Phase 4 grouped sigmoid ensemble reuses TRAIN groups across folds, so its
calibration file must reproduce `final_calibration_folds.csv` with added source
hashes. It requires `calibration_fold` and `role` (`estimator_fit` or
`sigmoid_fit`): every fold covers fit membership exactly once, groups cannot
cross roles inside a fold, and each image is held out exactly once across at
least three folds. The other four roles must be group/content disjoint.
Fit/calibration/decision membership is checked against the saved candidate and
development report, not just against file names. New Phase 4/5 runs record these
identities; old incomplete artifacts must not be patched to imitate them.

`decision.csv` also requires the effective `roi_domain`. Historical and
confirmation records need `relative_path`, `expected_label`, `roi_domain`
(`full_image` or `roi`), `source`, `negative_kind`, `qualified_review`.
Confirmation requires `qualified_review=True`; positive labels must belong to
the frozen classes. Negatives use `healthy`, `unsupported_condition`, or
`non_scalp`. ROI rows require JSON `bbox_xyxy` in native EXIF-corrected pixels.
All paths resolve under `--image-root`; byte hashes are checked before analysis.
Keep private role files under ignored `data/manifests/reliability_release/`.

```powershell
.venv/Scripts/python.exe scripts/release_reliability.py package --candidate outputs/results/reliability/phase4/run1/candidate.joblib --development outputs/results/reliability/phase5/external_development_run1 --roles data/manifests/reliability_release/run1 --destination models/kaggle_hair_diseases/reliability/run1
.venv/Scripts/python.exe scripts/release_reliability.py evaluate --candidate models/kaggle_hair_diseases/reliability/run1/bundle.joblib --baseline models/kaggle_hair_diseases/deep_bundle.joblib --roles data/manifests/reliability_release/run1 --image-root data --destination outputs/results/reliability/phase6/external_run1 --training-report outputs/results/reliability/phase4/run1/report.json --correctness outputs/results/reliability/phase6/correctness_run1.json
```

The correctness record is a trusted verification attestation from the test/CI
run, bound to `candidate_sha256`, with `gates.GATE-001.status` and
`gates.GATE-002.status` both `passed`. Its `source_digests` must match the
`sources` mapping written in the release `freeze.json`. A test of only legacy
assets cannot certify a new candidate. Missing or mismatched evidence blocks
promotion. The training report must match the original candidate, all three
declared seeds and GATE-003's fixed gain/paired-interval requirements.

Packaging creates a v4 bundle and JSON sidecar in a new directory and validates
the saved artifact offline. Evaluation freezes candidate, baseline, policy,
preprocessing, manifests, source hashes and uncertainty settings before reading
images. It evaluates the actual decode/ROI/app policy path, retains failures in
denominators, and writes historical, full-image, ROI and negative/source reports.
There are 2,000 whole-group bootstrap replicates. Historical results remain an
exposed regression benchmark; they never establish independent generalization.
Precision, FPR, accepted/positive group support, coverage and paired macro-F1
checks retain the plan's numerical gates. Unsupported domains and disabled
classes are explicit; no enabled classes or trivial coverage cannot pass.

An exclusive local registry under `models/<primary>/reliability/evaluation_registry/`
consumes each evaluation attempt, including interrupted attempts. Confirmation
groups/content cannot be reused by renaming the manifest or changing candidates.
Failed confirmation requires development followed by newly acquired confirmation
data. Preserve the registry; do not delete claims to retry sealed evidence.

Only after every required gate passes:

```powershell
.venv/Scripts/python.exe scripts/release_reliability.py promote --candidate models/kaggle_hair_diseases/reliability/run1/bundle.joblib --report outputs/results/reliability/phase6/external_run1/report.json
.venv/Scripts/python.exe scripts/release_reliability.py rollback --record models/kaggle_hair_diseases/rollback-PRINTED_ID.json
```

Promotion validates the saved candidate and bound gate report, preserves a
rollback record, then atomically replaces the single active pointer. Rollback
validates the old artifact and restores the pointer. Old model metadata and
artifact bytes are never rewritten. Only load trusted local joblib files.

Run verification locally:

```powershell
.venv/Scripts/python.exe -m pytest --basetemp=.pytest-release-default
.venv/Scripts/python.exe -m pytest --run-model-integration --basetemp=.pytest-release-offline
```

Default CI includes synthetic policy, identity, ROI and release regressions.
The separate manual `offline-model-integration` job takes a trusted workflow
run ID with an `offline-model-assets` artifact. Provision its repository-relative
weights, bundle, split and real sample-image paths; provisioning happens before
the tests and inference remains offline. Never use untrusted artifact sources.

### Experimental SCIN source study

The completed [experimental study](../reports/reliability_experimental_20261221.md)
uses the preserved v3 model and separate public SCIN data. Its head/neck source
labels are anatomical proxies; mechanical center crops are stress probes. This
study does not supply qualified scalp/healthy/lesion-ROI confirmation and cannot
promote a model. It found no feasible reporting policy under the declared
development constraints. The all-abstaining policy is retained as failed evidence.

The following commands were executed once in this workspace. Defaults use
exclusive destinations, so normal reruns are refused:

```powershell
.venv/Scripts/python.exe -u scripts/experimental_scin_study.py acquire
.venv/Scripts/python.exe -u scripts/experimental_scin_study.py audit
.venv/Scripts/python.exe -u scripts/experimental_scin_study.py evaluate
.venv/Scripts/python.exe -u scripts/compare_frozen_geometries.py
```

Only `acquire` accesses the network. It saves the publisher's SCIN license/schema
and metadata when missing, freezes selection and downloads one image per selected
case. Source files and identifying case-level outputs remain in ignored locations.
`audit` checks all primary images for exact/transformation-aware overlap and freezes
connected case/copy roles. It can be slow because the current ingestion helper
also recomputes relationships within the primary references.

`evaluate` freezes development-only score-family/threshold/OOD selection before
scoring its source holdout. It preserves full curves, disabled classes, coverage,
whole-group uncertainty, a Wilson interval supplement, mechanical crop diagnostics,
and an app/batched-score equivalence check. Role names in these experimental
manifests do not establish Phase 6 qualified confirmation. Case/content claims
survive failure and prevent reuse through renamed destinations; new confirmation
requires new data and a new frozen study definition.

`compare_frozen_geometries` reads content-checked TRAIN-scoped caches from the
real-data preparation. It runs the fixed C=0.03 baseline head over the existing
five grouped folds and three seeds for both geometries. It performs no tuning,
calibration or external inference. Its completed exploratory result is separate
from the full 27-recipe nested experiment and does not replace GATE-003.

### Augmentation robustness benchmark

The [completed benchmark](../reports/augmentation_benchmark_20261221.md) applies an
identity control and 11 declared transformations to 128 historical representatives
and the 122 previously evaluated SCIN cases. It measures the frozen v3 model;
there is no augmentation training, threshold tuning or new confirmation claim.

```powershell
.venv/Scripts/python.exe -u scripts/benchmark_augmentations.py
.venv/Scripts/python.exe scripts/plot_augmentation_benchmark.py
```

The historical sample retains one deterministic image per copy-group/label, with
equal total weight per original group. Each original and all its transformed
copies stay in their existing evaluation cohort. Variants include horizontal
flip, rotations +/-10 degrees, brightness/contrast +/-10%, Gaussian blur/noise
and 90%/75% center crops. Random noise is reproducible per original image.
Crop variants represent cropped uploads under the fixed full-image policy;
their inherited labels may lose relevant content. They do not validate native
ROI controls or clinically annotated lesion regions.

Private case manifests, source snapshots, per-input predictions and grouped
bootstrap results are saved under
`outputs/results/reliability/augmentation/external_benchmark_20261221/`.
Public report/CSV exports and PNG/SVG charts contain aggregates only. Timings
separate decoding, transformations and batched feature/score generation.
Failures stay in denominators; the original 249 groups remain the sampling units
throughout all 3,000 evaluated inputs.

Destinations are exclusive. For a deliberate repeat regression run, supply a new
`--destination` and `--report`; exports accept `--artifacts`, `--figure` and
`--table`. Reusing these exposed cases is permissible for robustness/regression
work and does not turn them into new independent confirmation data.
