# Dataset setup

The standard setup imports licensed datasets from local archives or extracted directories. The Kaggle dataset is used for the shipped model. SCIN was acquired separately for an exploratory external evaluation. The Streamlit app accepts uploads with the shipped model and weights. [SCIN study](../reports/reliability_experimental_20261221.md)

## What is known without downloading

The Kaggle public API exposes the *file listing* of the primary dataset without logging in. It was
recorded on 2026-10-25 in `data/manifests/kaggle_hair_diseases_remote_inventory.csv`:

| Property | Value (publisher listing, not an audit) |
|---|---|
| Dataset | `sundarannamalai/hair-diseases` (version 1) |
| License | CC BY-NC-SA 4.0 (non-commercial, share-alike, attribution required) |
| Files | 12,000 `.jpg`, about 592 MB |
| Layout | `Hair Diseases - Final/{train,val,test}/<Class>/<file>.jpg` |
| Classes (10) | Alopecia Areata, Contact Dermatitis, Folliculitis, Head Lice, Lichen Planus, Male Pattern Baldness, Psoriasis, Seborrheic Dermatitis, Telogen Effluvium, Tinea Capitis |
| Per class | 960 train / 120 val / 120 test, exactly |

The publisher split contains near-duplicate leakage. The December 23 audit found 235 photo groups across 12,000 images and used separate regrouped assignments for the experimental model. [Corpus audit](../reports/corpus_regroup/results.md)

## Option A (recommended): Kaggle "Hair Diseases", the primary source

Dataset fetching is disabled. Import the existing local archive instead:

```bash
python scripts/download_dataset.py --archive archive.zip --source kaggle_hair_diseases --version 1
```

The maintainer's local copy is already extracted and mapped. A fresh checkout requires its own archive or extracted data for training and the sample picker. The historical script name
is retained, but it never invokes Kaggle or reads credentials. Missing local data
fails clearly without a network fallback. For already extracted data, use
`--record-only --version 1`, then run `python scripts/audit_dataset.py`.

Source reference (retained for attribution only):
<https://www.kaggle.com/datasets/sundarannamalai/hair-diseases>.

Expected layout. Any wrapper folder name works, because the split folder is found anywhere in the path:

```
data/raw/kaggle_hair_diseases/
â”œâ”€â”€ SOURCE_INFO.json              (written by download_dataset.py: url, version, license, date)
â””â”€â”€ Hair Diseases - Final/
    â”œâ”€â”€ train/<Class Name>/*.jpg
    â”œâ”€â”€ val/<Class Name>/*.jpg     ("val", "valid" and "validation" are all recognised)
    â””â”€â”€ test/<Class Name>/*.jpg
```

A flat `data/raw/kaggle_hair_diseases/<Class Name>/*.jpg` layout without a publisher split also works.
The audit then creates a grouped 70/15/15 split.

## Option B: Roboflow "Maheshwariss HAIR AND SCALP" (region-classification research)

Use this source for a separate annotated-region experiment. It is an **object-detection** export with four labels:
`Contact Dermatitis`, `Hair-and-Scalp-Diseases-MPB-`, `Lichen-Planus` and `Psoriasis`. The raw names are
preserved. ScalpTrack classifies **ground-truth box crops**, which is *annotated-region classification*,
not whole-photo diagnosis.

1. Open <https://universe.roboflow.com/maheshwariss-workspace-nn7d1/hair-and-scalp-w3ih8> and sign in.
2. Pick a version, then *Download Dataset* â†’ format **YOLOv8** â†’ *Download zip to computer*.
3. Extract it into `data\raw\maheshwariss_hair_and_scalp\` so that `data.yaml` sits directly in that folder.
4. Record the provenance and audit:
   ```bash
   python scripts/download_dataset.py --source maheshwariss_hair_and_scalp --record-only --version <N>
   ```
   ```bash
   python scripts/audit_dataset.py --source maheshwariss_hair_and_scalp
   ```
Keep the shipped app configured for Kaggle unless you have provisioned a compatible application bundle for the alternate source.

All crops from one original image share that image's split, so crops never leak across splits.

## Option C: Roboflow "Litmers scalp" (demonstrations only)

37 listed images and 10 overlapping sign/condition labels. Use them only for demonstration and
failure-case figures. They are too few for a classifier. Same steps as Option B, folder
`data\raw\litmers_scalp\`.

## Not used

* The Aditi "hair-problem" Roboflow listing could not be verified. It stays unselected (spec 4.2).
* The SCIN exploratory study kept its external cases separate from Kaggle training.

## Privacy and licensing

* Keep `kaggle.json` and Roboflow keys outside the repository (`.gitignore` also excludes `kaggle.json`).
* `data/raw/` is git-ignored. Do not commit images, because the CC BY-NC-SA terms require attribution and
  non-commercial use.
* Notebook 07 blurs detected faces in saved figures and exports only box coordinates.
