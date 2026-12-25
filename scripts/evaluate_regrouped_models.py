"""Freeze a regrouped holdout, compare fixed recipes on development folds, then score once."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from photo_group_experiments import BASE, Recipe, feature_matrix, fit_head, group_weights
from regroup_corpus import OUT, SOURCE
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from scalptrack.deep import normalise


def load_views(rows):
    base = Path("data/derived")
    manifest = pd.read_csv(f"data/manifests/{SOURCE}_manifest.csv").set_index("image_id")
    views = []
    for paths in ([base / f"{SOURCE}_mobilenet_v2.npz"], sorted(base.glob("*letterbox*scope*.npz"))):
        vectors = {}
        for path in paths:
            with np.load(path) as data:
                ids = data["image_id"]
                assert list(data["file_hash"]) == manifest.loc[ids, "file_hash"].tolist()
                assert set(vectors).isdisjoint(ids)
                vectors.update(zip(ids, data["emb"]))
        views.append(
            feature_matrix(np.stack([vectors[i] for i in rows.image_id]).astype("float32"), rows.group_id)
        )
    return views


def kernel_scores(x, r, test, classes):
    # Average the training views within each revised group. Model nonlinear
    # differences between group centers in pooled MobileNet feature space.
    parts = r.groupby("group_id", sort=True).indices.values()
    anchors = normalise(np.stack([x[v, :-1].mean(0) for v in parts]))
    labels = np.array([r.canonical_label.iloc[v[0]] for v in parts])
    kernel = lambda q: np.exp(-4 * np.maximum(0, 1 - q @ anchors.T))
    model = KernelRidge(alpha=0.1, kernel="precomputed").fit(kernel(anchors), labels[:, None] == classes)
    logits = 8 * model.predict(kernel(test[:, :-1]))
    probs = np.exp(logits - logits.max(1, keepdims=True))
    return probs / probs.sum(1, keepdims=True)


def predict(rows, views, fit, held, seed, classes):
    r = rows.iloc[fit].reset_index(drop=True)
    assert set(r.group_id).isdisjoint(rows.iloc[held].group_id)
    base = fit_head(Recipe("logistic_regression", 0.03, BASE), views[0][fit], r, seed)
    pred = {"baseline": base.predict(views[0][held])}
    probs = []
    kernel = []
    for x in views:
        model = fit_head(Recipe("logistic_regression", 0.03, "equal_group"), x[fit], r, seed)
        assert np.array_equal(model.classes_, classes)
        probs.append(model.predict_proba(x[held]))
        kernel.append(kernel_scores(x[fit], r, x[held], classes))
    blend = np.mean(probs, axis=0)
    nonlinear = np.mean(kernel, axis=0)
    for name, scores in [("two_view", blend), ("kernel", nonlinear), ("combined", (blend + nonlinear) / 2)]:
        pred[name] = classes[scores.argmax(1)]
    return pred


def score(rows, col):
    return f1_score(
        rows.canonical_label, rows[col], average="macro", sample_weight=group_weights(rows.group_id)
    )


def run():
    rows = pd.read_csv(OUT / "memberships.csv")
    excluded = rows.groupby("group_id").agg(clean=("eligible", "all"), labels=("canonical_label", "nunique"))
    rows = rows[rows.group_id.isin(excluded.query("clean and labels==1").index)].reset_index(drop=True)
    groups = rows.drop_duplicates("group_id").sort_values("group_id")
    dev, hold = train_test_split(
        groups, test_size=0.20, stratify=groups.canonical_label, random_state=20261223
    )
    rows["role"] = np.where(rows.group_id.isin(dev.group_id), "development", "holdout")
    rows[["image_id", "group_id", "role", "canonical_label"]].to_csv(OUT / "split.csv", index=False)
    views = load_views(rows)
    classes = np.sort(rows.canonical_label.unique())
    assert set(hold.canonical_label) == set(classes)
    dev_idx = np.flatnonzero(rows.role == "development")
    eval_idx = np.flatnonzero(rows.role == "holdout")
    names = ["baseline", "two_view", "kernel", "combined"]
    results = []
    fold_rows = []
    for seed in (17, 42, 73):
        frames = []
        for fold, (train, val) in enumerate(
            StratifiedKFold(5, shuffle=True, random_state=seed).split(dev, dev.canonical_label)
        ):
            fit = np.flatnonzero(rows.group_id.isin(dev.iloc[train].group_id))
            held = np.flatnonzero(rows.group_id.isin(dev.iloc[val].group_id))
            fold_rows.extend((seed, fold, g) for g in dev.iloc[val].group_id)
            frames.append(rows.iloc[held].assign(**predict(rows, views, fit, held, seed, classes)))
        pred = pd.concat(frames)
        assert set(pred.index) == set(dev_idx) and pred.index.is_unique
        results.extend(dict(seed=seed, recipe=n, macro_f1=score(pred, n)) for n in names)
        print("completed folds", seed, flush=True)
    pd.DataFrame(fold_rows, columns=["seed", "validation_fold", "group_id"]).to_csv(
        OUT / "folds.csv", index=False
    )
    cv = pd.DataFrame(results)
    cv.to_csv(OUT / "development.csv", index=False)
    winner = cv.groupby("recipe").macro_f1.mean().idxmax()
    (OUT / "selected.txt").write_text(winner)
    pred = rows.iloc[eval_idx].assign(**predict(rows, views, dev_idx, eval_idx, 17, classes))
    pred[["image_id", "group_id", "canonical_label", "baseline", winner]].to_csv(
        OUT / "holdout_predictions.csv", index=False
    )
    from compare_frozen_geometries import paired_interval

    def as_frame(name):
        return pred.assign(expected_label=pred.canonical_label, reported_label=pred[name])

    result = dict(
        selected=winner,
        baseline=score(pred, "baseline"),
        candidate=score(pred, winner),
        paired_difference_interval=paired_interval(as_frame("baseline"), as_frame(winner), classes),
    )
    (OUT / "holdout.json").write_text(json.dumps(result, indent=2))
    print(result, flush=True)


if __name__ == "__main__":
    with threadpool_limits(2):
        run()
