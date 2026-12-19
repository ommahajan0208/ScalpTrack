"""Retrain the application bundle using an existing content-verified, group-safe v2 split.

Unlike train_deep.py's full research comparison, this does not require classical
feature caches or rerun split selection. Every original file hash is checked first.
No healthy class is enabled without a person-held-out validation protocol.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from embed_dataset import load_or_compute
from train_deep import MATCH_RECALL_TARGET, MATCH_WEIGHTS, fit_linear_head

from scalptrack import audit, deep
from scalptrack.classification import metrics
from scalptrack.config import load_config, project_path
from scalptrack.io_utils import file_sha256


def verified_split(cfg):
    source = cfg["datasets"]["primary"]
    manifest = audit.load_manifest(project_path(cfg, "manifests", f"{source}_manifest.csv"))
    manifest = manifest[manifest["split"].isin(audit.SPLITS)].copy()
    split = pd.read_csv(project_path(cfg, "manifests", f"{source}_splits_v2.csv"))
    if manifest.image_id.duplicated().any() or split.image_id.duplicated().any():
        raise ValueError("Manifest/split image IDs must be unique")
    if set(split.image_id) != set(manifest.image_id):
        raise ValueError("Saved split does not cover the audited images exactly")
    table = manifest.merge(
        split[["image_id", "copy_group_v2", "split_v2"]], on="image_id", validate="one_to_one"
    )
    base = Path(cfg["root"]) / cfg["datasets"]["sources"][source]["dir"]
    for index, row in enumerate(table.itertuples(), start=1):
        if file_sha256(base / row.relative_path) != row.file_hash:
            raise ValueError(f"Image content changed; rerun audit and split generation: {row.relative_path}")
        if index % 1000 == 0:
            print(f"[rebuild] Verified {index}/{len(table)} original image hashes", flush=True)
    retained = table[table.split_v2.isin(audit.SPLITS)]
    for group in ("copy_group_v2", "duplicate_group_id", "file_hash"):
        if (retained.groupby(group).split_v2.nunique() > 1).any():
            raise ValueError(f"Saved split leaks {group} across boundaries")
    for name in audit.SPLITS:
        if set(retained.loc[retained.split_v2 == name, "canonical_label"]) != set(retained.canonical_label):
            raise ValueError(f"Saved split lacks class coverage in {name}")
    return table


def main():
    cfg = load_config()
    source = cfg["datasets"]["primary"]
    table = verified_split(cfg)
    print(f"[rebuild] Verified {len(table)} image hashes and saved split boundaries", flush=True)
    ids, embeddings = load_or_compute(cfg, source)
    lookup = dict(zip(ids, embeddings))
    table = table[table.split_v2.isin(audit.SPLITS)].reset_index(drop=True)
    x = np.stack([lookup[i] for i in table.image_id])
    y = table.canonical_label.to_numpy()
    classes = sorted(set(y))
    tr, va, te = (table.split_v2.to_numpy() == name for name in ("train", "validation", "test"))
    head, best_c, selection = fit_linear_head(x[tr], y[tr], x[va], y[va], classes, cfg["seed"])
    scorers = {
        w: deep.MatchScorer(head, x[tr], y[tr], weight=w).calibrate(x[va], y[va]) for w in MATCH_WEIGHTS
    }
    val_f1 = {
        w: metrics(y[va], np.array(s.match_classes)[s(x[va]).argmax(1)], classes)["macro_f1"]
        for w, s in scorers.items()
    }
    scorer = scorers[max(val_f1, key=val_f1.get)]
    thresholds, calibration = deep.calibrate_condition_thresholds(
        scorer(x[va]), y[va], classes, MATCH_RECALL_TARGET
    )
    similarity, _ = deep.max_similarity(x[va], x[tr])
    payload = (
        table[["image_id", "split_v2", "canonical_label", "file_hash"]]
        .sort_values("image_id")
        .to_json(orient="records")
    )
    bundle = {
        **deep.make_bundle_metadata(
            cfg,
            source,
            cfg["datasets"]["sources"][source].get("version"),
            hashlib.sha256(payload.encode()).hexdigest(),
            {
                "method": "validation_quantile",
                "target_recall": MATCH_RECALL_TARGET,
                "per_condition": calibration,
            },
        ),
        "model_type": "frozen_mobilenetv2_linear_head",
        "model": head,
        "match_scorer": scorer,
        "classes": list(head.classes_),
        "condition_thresholds": thresholds,
        "match_level": min(thresholds.values()),
        "ood_similarity_threshold": float(np.percentile(similarity, 1)),
        "healthy_label": None,
        "healthy_threshold": 0.5,
        "model_id": f"{source}__mobilenetv2_linear_C{best_c:g}__seed{cfg['seed']}__v3",
        "data_provenance": "real",
        "trained_on": source,
        "seed": cfg["seed"],
        "split": "existing v2 copy groups; content hashes and boundary separation verified",
    }
    deep.validate_bundle(bundle, cfg)
    test = metrics(y[te], head.predict(x[te]), classes)
    scores = scorer(x[te])
    report = {
        "dataset": {
            "source": source,
            "usable_images": len(table),
            "split_v2_counts": pd.crosstab(table.canonical_label, table.split_v2).to_dict(),
        },
        "after_embedding_head_v2_split": {
            k: test[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1")
        },
        "after_per_class": test["per_class"],
        "after_confusion_matrix": test["confusion_matrix"],
        "classes": classes,
        "validation_selection": selection.to_dict("records"),
        "thresholds": {"per_condition": calibration, "ood_similarity": bundle["ood_similarity_threshold"]},
        "match_scores": {
            "weight_selection_val_macro_f1": val_f1,
            "test": metrics(y[te], np.array(classes)[scores.argmax(1)], classes),
        },
        "healthy": None,
        "healthy_disabled_reason": "No person-held-out healthy validation protocol is available",
        "model_id": bundle["model_id"],
        "split_hash": bundle["split_hash"],
        "note": "Application rebuild; no classical comparison or shortcut/OOD probe rerun",
    }
    model_dir = project_path(cfg, "models", source)
    model_dir.mkdir(parents=True, exist_ok=True)
    target = model_dir / "deep_bundle.joblib"
    temporary = target.with_suffix(".pending")
    joblib.dump(bundle, temporary, compress=3)
    deep.validate_bundle(joblib.load(temporary), cfg)
    if target.exists():
        import shutil

        backup = model_dir / "deep_bundle.previous.joblib"
        if not backup.exists():
            shutil.copy2(target, backup)
    temporary.replace(target)
    sidecar = {k: v for k, v in bundle.items() if k not in ("model", "match_scorer")}
    target.with_suffix(".json").write_text(json.dumps(sidecar, indent=2, default=str), encoding="utf-8")
    results = project_path(cfg, "results", "model_v2")
    results.mkdir(parents=True, exist_ok=True)
    (results / "metrics.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    pd.DataFrame(test["per_class"]).T.to_csv(results / "per_class_test.csv")
    print(json.dumps(report["after_embedding_head_v2_split"], indent=2), flush=True)
    print(f"[rebuild] Saved and validated {target}", flush=True)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=2):
        main()
