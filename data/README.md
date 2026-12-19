# data/

Local data setup (2026-12-19): the supplied root `archive.zip` contains 12,000
images and is extracted to `raw/kaggle_hair_diseases/Hair Diseases - Final/`.
Its SHA-256 is `fb2dfd7a05df1dcdcb5c04b26af1ca5f6cf0223b67ff97bc92c84a58336429a7`,
identical to the official Kaggle version 1 archive. The existing default config
already maps this location. Download/source metadata is stored in the ignored
`raw/kaggle_hair_diseases/SOURCE_INFO.json`; images and archive stay untracked.

| Folder | Contents | Committed? |
|---|---|---|
| `raw/` | Immutable downloaded exports, one folder per source (`kaggle_hair_diseases/`, `maheshwariss_hair_and_scalp/`, `litmers_scalp/`) plus `SOURCE_INFO.json` | **No** (git-ignored, licensed data) |
| `manifests/` | Audit outputs: `<source>_manifest.csv` (one row per original image plus linked crop rows), `<source>_splits.csv`, `<source>_audit_report.json`, `capability_audit.csv`; also `kaggle_hair_diseases_remote_inventory.csv` (publisher file listing, metadata only) | yes (small text) |
| `derived/` | Cached feature tables (`<source>_features.csv`) with image ids that link back to the manifest | No (regenerated) |
| `synthetic/` | Reserved for saved synthetic fixtures. Fixtures are normally generated deterministically in memory by `scalptrack.synthetic` and never mixed with real splits | yes |

Real stereo capture data belongs under `raw/stereo_controlled/` (ignored by
git). See `docs/stereo_data_policy.md`. Pair JSON records and calibration JSON
must be retained with the images; do not treat synthetic stereo outputs as real
stereo evidence.

Download instructions: `docs/dataset_setup.md`.
