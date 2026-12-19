# How to run ScalpTrack

Step-by-step instructions for a Windows machine. The commands also work on macOS/Linux; there, use
`source .venv/bin/activate` instead of `.venv\Scripts\activate`.

Expected total time on a typical laptop CPU: about **25–35 minutes** the first time (most of it is
feature extraction on 12,000 images). Later runs reuse cached features and take a few minutes.

---

## 1. Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.11–3.13 | Repaired runtime verified with 3.11.9. Check with `python --version` |
| Git | To clone the repository |
| ~4 GB free disk | Dataset/archive, CPU environment, offline weights and generated outputs |
| Local dataset archive | Use the supplied `archive.zip`; no Kaggle account or API is used |

No GPU is needed.

## 2. Get the code and create the environment

```bash
git clone https://github.com/RiddhiGopalani/ScalpTrack.git
```

```bash
cd ScalpTrack
```

```bash
python -m venv .venv
```

```bash
.venv\Scripts\activate
```

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
```

```bash
python -m pip install -r requirements.txt
```

```bash
python -m pip install -e .
```

Check the installation (it should finish with "passed" and no failures):

```bash
python -m pytest
```

The default test suite is lightweight: it uses synthetic fixtures and does not
download weights, require the dataset, or execute the full pretrained model.
The same suite runs in CI on Windows and Linux after an editable install.
Pytest uses its standard operating-system temporary directory; it does not reuse old repository temp folders.

> Keep `opencv-python-headless` below version 5. OpenCV 5 removed the Haar face detector from the main
> package, and `requirements.txt` already pins a compatible version.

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
is retained for attribution. See [local dataset setup](docs/dataset_setup.md) for details.

## 4. Run the pipeline

Run these in order. Each step writes files that the next one reads.

### 4.1 Audit the dataset (about 2 minutes)

```bash
python scripts/audit_dataset.py
```

This decodes every image, finds duplicates and augmented copies, excludes copies that carry
conflicting labels, and writes a leakage-safe train/validation/test split to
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

Package installation during environment setup is separate from dataset/model execution.
For a CPU-only environment, install the supported pair before installing the package:

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
```

```bash
python scripts/embed_dataset.py
```

```bash
python scripts/train_deep.py
```

`embed_dataset.py` extracts frozen MobileNetV2 features for all images (about 5 minutes, cached in
`data/derived/`). `train_deep.py` builds the strict copy-grouped split, trains and selects the model on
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

The application labels classification, quality, segmentation, hair measurement,
stereo/depth, and ROI detection as separate capabilities. Segmentation,
measurements, and depth are research outputs; they are not clinical measurements
or evidence that the classifier is medically validated.
